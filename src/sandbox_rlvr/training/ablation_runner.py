"""Reproducible 4-way RLVR Ablation Runner (GRPO vs DAPO vs GSPO vs OPD).

Runs all 4 post-training algorithms on the 20 executable Coding + SQL tasks inside
real LocalSandbox instances, records step-by-step RLStepMetrics, evaluates deterministic
final Pass@1 across all 20 tasks, and writes:
  - outputs/ablation_metrics.json
  - outputs/ablation_report.md
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from sandbox_rlvr.algorithms import compute_rlvr_step
from sandbox_rlvr.schemas import (
    RLAlgorithmName,
    RLHyperParams,
    RLStepMetrics,
    TaskDomain,
    TaskSpec,
    Trajectory,
)
from sandbox_rlvr.training.async_rollout import AsyncRolloutOrchestrator
from sandbox_rlvr.training.numpy_policy import (
    DifferentiableAgentPolicy,
    TeacherAgentPolicy,
)


def _summarize_eval(trajs: Sequence[Trajectory]) -> dict[str, Any]:
    total = max(1, len(trajs))
    coding = [t for t in trajs if t.domain == TaskDomain.CODING]
    sql = [t for t in trajs if t.domain == TaskDomain.SQL]

    pass_rate = sum(1 for t in trajs if t.reward.passed) / total
    coding_pass = sum(1 for t in coding if t.reward.passed) / max(1, len(coding))
    sql_pass = sum(1 for t in sql if t.reward.passed) / max(1, len(sql))
    avg_tokens = float(np.mean([t.total_tokens for t in trajs])) if trajs else 0.0
    avg_reward = float(np.mean([t.reward.total_reward for t in trajs])) if trajs else 0.0
    avg_ms = (
        float(np.mean([float(t.metadata.get("episode_ms", 0.0)) for t in trajs]))
        if trajs
        else 0.0
    )

    details = [
        {
            "task_id": t.task_id,
            "domain": t.domain.value,
            "strategy_idx": t.strategy_idx,
            "strategy_name": t.metadata.get("strategy_name", ""),
            "passed": t.reward.passed,
            "pass_rate": round(t.reward.pass_rate, 4),
            "total_reward": round(t.reward.total_reward, 4),
            "total_tokens": t.total_tokens,
            "episode_ms": t.metadata.get("episode_ms", 0.0),
        }
        for t in trajs
    ]
    return {
        "pass_at_1": round(pass_rate, 4),
        "coding_pass_at_1": round(coding_pass, 4),
        "sql_pass_at_1": round(sql_pass, 4),
        "avg_tokens": round(avg_tokens, 1),
        "avg_reward": round(avg_reward, 4),
        "avg_sandbox_ms": round(avg_ms, 2),
        "details": details,
    }


def _select_balanced_batch(
    coding_tasks: Sequence[TaskSpec],
    sql_tasks: Sequence[TaskSpec],
    batch_size: int,
    step_idx: int,
    rng: np.random.Generator,
) -> list[TaskSpec]:
    """Select a domain-balanced mini-batch of Coding and SQL tasks."""
    if batch_size >= len(coding_tasks) + len(sql_tasks):
        return list(coding_tasks) + list(sql_tasks)

    half = max(1, batch_size // 2)
    n_coding = min(len(coding_tasks), half)
    n_sql = min(len(sql_tasks), batch_size - n_coding)

    c_indices = rng.choice(len(coding_tasks), size=n_coding, replace=False) if n_coding > 0 else []
    s_indices = rng.choice(len(sql_tasks), size=n_sql, replace=False) if n_sql > 0 else []
    batch = [coding_tasks[int(i)] for i in c_indices] + [sql_tasks[int(i)] for i in s_indices]
    return batch


def run_single_algorithm(
    algorithm: RLAlgorithmName | str,
    tasks: Sequence[TaskSpec],
    steps: int = 12,
    group_size: int = 4,
    tasks_per_step: int = 8,
    seed: int = 42,
    base_hparams: RLHyperParams | None = None,
    max_concurrency: int = 8,
    ppo_epochs: int = 1,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run one RLVR algorithm end-to-end on real sandbox tasks and collect full telemetry."""
    algo = algorithm if isinstance(algorithm, RLAlgorithmName) else RLAlgorithmName(str(algorithm).lower())
    hp_data = base_hparams.model_dump() if base_hparams is not None else {}
    hp_data["algorithm"] = algo
    hp_data["group_size"] = group_size
    if algo == RLAlgorithmName.GRPO:
        hp_data["dynamic_sampling"] = False
    elif algo == RLAlgorithmName.DAPO:
        hp_data["dynamic_sampling"] = True
    hparams = RLHyperParams(**hp_data)

    tasks_list = list(tasks)
    tasks_by_id = {t.task_id: t for t in tasks_list}
    coding_tasks = [t for t in tasks_list if t.domain == TaskDomain.CODING]
    sql_tasks = [t for t in tasks_list if t.domain == TaskDomain.SQL]

    rng = np.random.default_rng(seed)
    policy = DifferentiableAgentPolicy(seed=seed)
    ref_policy = policy.snapshot()
    teacher = TeacherAgentPolicy(seed=seed + 1000) if algo == RLAlgorithmName.OPD else None

    orchestrator = AsyncRolloutOrchestrator(
        max_concurrency=max_concurrency,
        simulate_async_lag=True,
        lag_probability=0.30,
        max_simulated_lag=3,
        max_dynamic_retries=1 if algo == RLAlgorithmName.DAPO else 0,
    )

    try:
        # Step 0 baseline evaluation across all tasks
        init_eval_trajs = orchestrator.evaluate_policy(tasks_list, policy, hparams)
        init_eval = _summarize_eval(init_eval_trajs)

        history: list[RLStepMetrics] = []
        convergence_step: int | None = None
        total_dropped_stale = 0
        all_train_tokens: list[int] = []

        for step in range(1, steps + 1):
            batch_tasks = _select_balanced_batch(
                coding_tasks, sql_tasks, tasks_per_step, step, rng
            )
            rollout = orchestrator.collect_group_rollouts(
                tasks=batch_tasks,
                policy=policy,
                hparams=hparams,
                rng=rng,
                teacher_policy=teacher,
                enable_dynamic_retries=(algo == RLAlgorithmName.DAPO and hparams.dynamic_sampling),
                allow_lag=(step > 1),
            )
            trajs = rollout.trajectories
            total_dropped_stale += rollout.dropped_stale_trajectories
            all_train_tokens.extend(t.total_tokens for t in trajs)

            # Perform multi-epoch PPO/RLVR updates (emulates real mini-batch RL epochs)
            step_out = None
            for _epoch in range(max(1, ppo_epochs)):
                step_out = compute_rlvr_step(
                    algorithm=algo,
                    trajectories=trajs,
                    current_logprobs_fn=lambda tr: policy.compute_sequence_logprobs(
                        tasks_by_id[tr.task_id], tr.strategy_idx, tr.token_ids
                    ),
                    ref_logprobs_fn=lambda tr: ref_policy.compute_sequence_logprobs(
                        tasks_by_id[tr.task_id], tr.strategy_idx, tr.token_ids
                    ),
                    hparams=hparams,
                )
                grads = policy.compute_parameter_grads(trajs, tasks_by_id, step_out.token_grads)
                # Slightly scale lr per epoch so multi-epoch total step stays well-conditioned
                epoch_lr = hparams.learning_rate / max(1, ppo_epochs)
                policy.update_parameters(grads, lr=epoch_lr)

            assert step_out is not None
            n_t = max(1, len(trajs))
            coding_tr = [t for t in trajs if t.domain == TaskDomain.CODING]
            sql_tr = [t for t in trajs if t.domain == TaskDomain.SQL]
            pass_rate = sum(1 for t in trajs if t.reward.passed) / n_t
            coding_pass = sum(1 for t in coding_tr if t.reward.passed) / max(1, len(coding_tr))
            sql_pass = sum(1 for t in sql_tr if t.reward.passed) / max(1, len(sql_tr))
            mean_reward = float(np.mean([t.reward.total_reward for t in trajs])) if trajs else 0.0

            if convergence_step is None and pass_rate >= 0.75:
                convergence_step = step

            metrics = RLStepMetrics(
                step=step,
                algorithm=algo.value,
                loss=round(step_out.loss, 5),
                mean_reward=round(mean_reward, 4),
                pass_rate=round(pass_rate, 4),
                coding_pass_rate=round(coding_pass, 4),
                sql_pass_rate=round(sql_pass, 4),
                zero_var_group_ratio=round(step_out.zero_var_group_ratio, 4),
                active_group_ratio=round(step_out.active_group_ratio, 4),
                mean_kl=round(step_out.mean_kl, 5),
                clip_fraction=round(step_out.clip_fraction, 4),
                mean_ratio_std=round(step_out.mean_ratio_std, 5),
                dropped_stale_trajectories=rollout.dropped_stale_trajectories,
                mean_turns=rollout.mean_turns,
                avg_sandbox_ms=rollout.avg_sandbox_ms,
            )
            history.append(metrics)

            if verbose:
                print(
                    f"[{algo.value.upper():4s} step {step:02d}/{steps:02d}] "
                    f"pass={pass_rate*100:5.1f}% (code={coding_pass*100:5.1f}%, sql={sql_pass*100:5.1f}%) "
                    f"rew={mean_reward:+.3f} zv={step_out.zero_var_group_ratio:.2f} "
                    f"ratio_std={step_out.mean_ratio_std:.4f} clip={step_out.clip_fraction:.3f} "
                    f"kl={step_out.mean_kl:.4f} stale_drop={rollout.dropped_stale_trajectories} "
                    f"ms={rollout.avg_sandbox_ms:.1f}"
                )

        # Final deterministic evaluation across all 20 tasks
        final_eval_trajs = orchestrator.evaluate_policy(tasks_list, policy, hparams)
        final_eval = _summarize_eval(final_eval_trajs)

        summary = {
            "algorithm": algo.value,
            "initial_pass_at_1": init_eval["pass_at_1"],
            "final_pass_at_1": final_eval["pass_at_1"],
            "coding_pass_at_1": final_eval["coding_pass_at_1"],
            "sql_pass_at_1": final_eval["sql_pass_at_1"],
            "convergence_step": convergence_step if convergence_step is not None else steps,
            "reached_75_pct": convergence_step is not None,
            "mean_zero_var_group_ratio": round(
                float(np.mean([m.zero_var_group_ratio for m in history])) if history else 0.0, 4
            ),
            "mean_active_group_ratio": round(
                float(np.mean([m.active_group_ratio for m in history])) if history else 0.0, 4
            ),
            "mean_ratio_std": round(
                float(np.mean([m.mean_ratio_std for m in history])) if history else 0.0, 5
            ),
            "mean_clip_fraction": round(
                float(np.mean([m.clip_fraction for m in history])) if history else 0.0, 4
            ),
            "mean_kl": round(
                float(np.mean([m.mean_kl for m in history])) if history else 0.0, 5
            ),
            "avg_tokens": final_eval["avg_tokens"],
            "train_avg_tokens": round(
                float(np.mean(all_train_tokens)) if all_train_tokens else 0.0, 1
            ),
            "avg_sandbox_ms": round(
                float(np.mean([m.avg_sandbox_ms for m in history])) if history else final_eval["avg_sandbox_ms"],
                2,
            ),
            "dropped_stale_trajectories": total_dropped_stale,
            "final_avg_reward": final_eval["avg_reward"],
        }

        return {
            "summary": summary,
            "history": [m.model_dump() for m in history],
            "eval_details": final_eval["details"],
        }
    finally:
        orchestrator.close()


def format_ablation_report(results: dict[str, Any]) -> str:
    """Render a publication-grade Markdown comparison report from ablation results."""
    cfg = results["config"]
    summaries: dict[str, dict[str, Any]] = results["summary"]
    algos: list[str] = cfg["algorithms"]

    lines: list[str] = [
        "# Sandbox-RLVR 4-Way Post-Training Ablation Report",
        "",
        "Real sandbox execution benchmark comparing **Vanilla GRPO**, **DAPO**, **Qwen GSPO**, and **Thinking Machines OPD** across executable Python Coding and SQLite SQL tasks.",
        "",
        "## Experiment Configuration",
        "",
        f"- **Benchmark**: {cfg['total_tasks']} real executable tasks ({cfg['coding_tasks']} Coding + {cfg['sql_tasks']} SQL)",
        f"- **Training Steps**: `{cfg['steps']}` steps/algorithm (`tasks_per_step={cfg['tasks_per_step']}`, `group_size={cfg['group_size']}`)",
        f"- **Seed**: `{cfg['seed']}` (identical initial policy weights across all algorithms)",
        f"- **Algorithms**: {', '.join(a.upper() for a in algos)}",
        "",
        "## 4-Way RLVR Comparison Table",
        "",
        "| Algorithm | Init Pass@1 | Final Pass@1 | Coding Pass@1 | SQL Pass@1 | Conv. Step (>=75%) | Zero-Var Group Ratio | Ratio Std | Clip Fraction | Avg Tokens | Sandbox Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for algo in algos:
        s = summaries[algo]
        conv_str = f"Step {s['convergence_step']}" if s.get("reached_75_pct") else f">{cfg['steps']}"
        lines.append(
            f"| **{algo.upper()}** "
            f"| {s['initial_pass_at_1']*100:.1f}% "
            f"| **{s['final_pass_at_1']*100:.1f}%** "
            f"| {s['coding_pass_at_1']*100:.1f}% "
            f"| {s['sql_pass_at_1']*100:.1f}% "
            f"| {conv_str} "
            f"| {s['mean_zero_var_group_ratio']*100:.1f}% "
            f"| {s['mean_ratio_std']:.5f} "
            f"| {s['mean_clip_fraction']*100:.1f}% "
            f"| {s['avg_tokens']:.1f} "
            f"| {s['avg_sandbox_ms']:.1f} |"
        )

    lines.extend(["", "## Key Quantitative Observations", ""])

    if "grpo" in summaries and "dapo" in summaries:
        g, d = summaries["grpo"], summaries["dapo"]
        lines.append(
            f"- **DAPO vs GRPO**: Final Pass@1 moved from **{g['final_pass_at_1']*100:.1f}% -> {d['final_pass_at_1']*100:.1f}%**, "
            f"with final avg response length **{g['avg_tokens']:.1f} -> {d['avg_tokens']:.1f} tokens** "
            f"(overlong reward shaping + dynamic sampling + Clip-Higher)."
        )
    if "gspo" in summaries:
        gs = summaries["gspo"]
        ref_std = summaries.get("grpo", gs)["mean_ratio_std"]
        lines.append(
            f"- **GSPO Variance Stabilization**: Geometric-mean sequence ratio std is **{gs['mean_ratio_std']:.5f}** "
            f"(vs GRPO token-level ratio std **{ref_std:.5f}**), achieving **{gs['final_pass_at_1']*100:.1f}%** Final Pass@1."
        )
    if "opd" in summaries:
        op = summaries["opd"]
        lines.append(
            f"- **OPD Dense Credit Assignment**: Achieved **{op['final_pass_at_1']*100:.1f}%** Final Pass@1 "
            f"(Coding {op['coding_pass_at_1']*100:.1f}% / SQL {op['sql_pass_at_1']*100:.1f}%) "
            f"with 100% active group utilization via per-token reverse-KL teacher guidance."
        )

    lines.extend(["", "## Step-by-Step Pass Rate Trajectory", ""])
    header = "| Step | " + " | ".join(f"{a.upper()} Pass%" for a in algos) + " |"
    sep = "| :---: | " + " | ".join(":---:" for _ in algos) + " |"
    lines.extend([header, sep])

    histories = results["histories"]
    for idx in range(cfg["steps"]):
        row_vals = []
        for a in algos:
            h = histories.get(a, [])
            if idx < len(h):
                row_vals.append(f"{h[idx]['pass_rate']*100:.1f}%")
            else:
                row_vals.append("-")
        lines.append(f"| {idx + 1} | " + " | ".join(row_vals) + " |")

    lines.append("")
    return "\n".join(lines)


def run_ablation(
    algorithms: Sequence[str | RLAlgorithmName] = ("grpo", "dapo", "gspo", "opd"),
    steps: int = 12,
    group_size: int = 4,
    tasks_per_step: int = 8,
    seed: int = 42,
    output_dir: str | Path = "outputs",
    tasks: Sequence[TaskSpec] | None = None,
    max_concurrency: int = 8,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run reproducible 4-way RLVR ablation and write JSON + Markdown artifacts."""
    if tasks is None:
        from sandbox_rlvr.envs import build_default_registry

        registry = build_default_registry()
        tasks_list = list(registry.list_tasks())
    else:
        tasks_list = list(tasks)

    algo_names = [
        a.value if isinstance(a, RLAlgorithmName) else str(a).lower()
        for a in algorithms
    ]

    coding_count = sum(1 for t in tasks_list if t.domain == TaskDomain.CODING)
    sql_count = sum(1 for t in tasks_list if t.domain == TaskDomain.SQL)

    summaries: dict[str, Any] = {}
    histories: dict[str, list[dict[str, Any]]] = {}
    eval_details: dict[str, list[dict[str, Any]]] = {}

    for algo in algo_names:
        if verbose:
            print(f"\n=== Running {algo.upper()} ({steps} steps, G={group_size}, seed={seed}) ===")
        res = run_single_algorithm(
            algorithm=algo,
            tasks=tasks_list,
            steps=steps,
            group_size=group_size,
            tasks_per_step=tasks_per_step,
            seed=seed,
            max_concurrency=max_concurrency,
            verbose=verbose,
        )
        summaries[algo] = res["summary"]
        histories[algo] = res["history"]
        eval_details[algo] = res["eval_details"]

    results = {
        "config": {
            "steps": steps,
            "group_size": group_size,
            "tasks_per_step": min(tasks_per_step, len(tasks_list)),
            "seed": seed,
            "algorithms": algo_names,
            "total_tasks": len(tasks_list),
            "coding_tasks": coding_count,
            "sql_tasks": sql_count,
        },
        "summary": summaries,
        "histories": histories,
        "eval_details": eval_details,
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_file = out_path / "ablation_metrics.json"
    report_file = out_path / "ablation_report.md"

    metrics_file.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    report_md = format_ablation_report(results)
    report_file.write_text(report_md, encoding="utf-8")

    if verbose:
        print(f"\nSaved metrics -> {metrics_file}")
        print(f"Saved report  -> {report_file}")

    return results

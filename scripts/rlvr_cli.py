"""Unified CLI for Sandbox-RLVR Agent (list-tasks, run-task, vault-demo, ablation, serve)."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

# Ensure src/ is importable when invoked directly via `python scripts/rlvr_cli.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sandbox_rlvr.schemas import (
    ActionType,
    AgentAction,
    RewardBreakdown,
    SandboxConfig,
    TaskDomain,
    TaskSpec,
)
from sandbox_rlvr.server import _create_local_sandbox, _invoke_ablation_runner, run_vault_demo


def _load_registry():
    from sandbox_rlvr.envs import build_default_registry

    return build_default_registry()


def _get_all_tasks(registry: Any, domain: str | None = None, difficulty: str | None = None) -> list[TaskSpec]:
    domain_enum = TaskDomain(domain.lower()) if domain else None
    if hasattr(registry, "list_tasks"):
        sig = inspect.signature(registry.list_tasks)
        kwargs: dict[str, Any] = {}
        if "domain" in sig.parameters and domain_enum is not None:
            kwargs["domain"] = domain_enum
        if "difficulty" in sig.parameters and difficulty is not None:
            kwargs["difficulty"] = difficulty
        tasks = registry.list_tasks(**kwargs)
    elif hasattr(registry, "all_tasks"):
        tasks = list(registry.all_tasks())
    else:
        tasks = list(getattr(registry, "tasks", []))

    out: list[TaskSpec] = []
    for t in tasks:
        if domain_enum is not None and t.domain != domain_enum:
            continue
        if difficulty is not None and t.difficulty != difficulty:
            continue
        out.append(t)
    return out


def cmd_list_tasks(args: argparse.Namespace) -> int:
    registry = _load_registry()
    tasks = _get_all_tasks(registry, domain=args.domain, difficulty=args.difficulty)

    if args.json:
        print(json.dumps([t.model_dump() for t in tasks], indent=2, ensure_ascii=False))
        return 0

    print(f"Found {len(tasks)} task(s):")
    print(f"{'TASK_ID':<14} {'DOMAIN':<8} {'DIFF':<8} {'STRATS':<7} TITLE")
    print("-" * 78)
    for t in tasks:
        print(
            f"{t.task_id:<14} {t.domain.value:<8} {t.difficulty:<8} "
            f"{len(t.candidate_strategies):<7} {t.title}"
        )
    return 0


def _run_coding_task(task: TaskSpec, strategy_arg: str) -> RewardBreakdown:
    from sandbox_rlvr.envs import CodingSandboxEnv

    config = SandboxConfig(backend="local", timeout_seconds=5.0)
    sandbox = _create_local_sandbox(config)
    try:
        env = CodingSandboxEnv()
        env.reset(task, sandbox)

        if strategy_arg == "reference":
            code = task.reference_solution
            uses_inspect = True
            uses_public_test = True
            token_len = max(80, len(code) // 4)
        else:
            idx = int(strategy_arg)
            if not (0 <= idx < len(task.candidate_strategies)):
                raise ValueError(f"Strategy index must be 'reference' or 0..{len(task.candidate_strategies) - 1}")
            strat = task.candidate_strategies[idx]
            code = strat.get("code", task.reference_solution)
            uses_inspect = bool(strat.get("uses_inspect", False))
            uses_public_test = bool(strat.get("uses_public_test", False))
            token_len = int(strat.get("token_length", max(80, len(code) // 4)))

        if uses_inspect:
            env.step(AgentAction(action_type=ActionType.INSPECT, payload={"path": task.target_file}))
        env.step(
            AgentAction(
                action_type=ActionType.EDIT_FILE,
                payload={"path": task.target_file, "content": code},
            )
        )
        if uses_public_test:
            env.step(AgentAction(action_type=ActionType.RUN_TESTS, payload={}))
        env.step(AgentAction(action_type=ActionType.SUBMIT, payload={"total_tokens": token_len}))

        verify_sig = inspect.signature(env.verify)
        if "total_tokens" in verify_sig.parameters:
            return env.verify(total_tokens=token_len)
        return env.verify()
    finally:
        sandbox.destroy()


def _run_sql_task(task: TaskSpec, strategy_arg: str) -> RewardBreakdown:
    from sandbox_rlvr.envs import SQLSandboxEnv

    config = SandboxConfig(backend="local", timeout_seconds=5.0)
    sandbox = _create_local_sandbox(config)
    try:
        env = SQLSandboxEnv()
        env.reset(task, sandbox)

        if strategy_arg == "reference":
            sql = task.reference_sql
            uses_inspect = True
            token_len = max(60, len(sql) // 4)
        else:
            idx = int(strategy_arg)
            if not (0 <= idx < len(task.candidate_strategies)):
                raise ValueError(f"Strategy index must be 'reference' or 0..{len(task.candidate_strategies) - 1}")
            strat = task.candidate_strategies[idx]
            sql = strat.get("sql", task.reference_sql)
            uses_inspect = bool(strat.get("uses_inspect", False))
            token_len = int(strat.get("token_length", max(60, len(sql) // 4)))

        if uses_inspect:
            env.step(AgentAction(action_type=ActionType.INSPECT, payload={}))
        env.step(AgentAction(action_type=ActionType.RUN_SQL, payload={"query": sql, "sql": sql}))
        env.step(
            AgentAction(
                action_type=ActionType.SUBMIT,
                payload={"query": sql, "sql": sql, "total_tokens": token_len},
            )
        )

        verify_sig = inspect.signature(env.verify)
        if "total_tokens" in verify_sig.parameters:
            return env.verify(total_tokens=token_len)
        return env.verify()
    finally:
        sandbox.destroy()


def cmd_run_task(args: argparse.Namespace) -> int:
    registry = _load_registry()
    task = None
    if hasattr(registry, "get_task"):
        try:
            task = registry.get_task(args.task_id)
        except KeyError:
            task = None
    if task is None:
        all_tasks = _get_all_tasks(registry)
        task = next((t for t in all_tasks if t.task_id == args.task_id), None)
        if task is None:
            prefix_matches = [t for t in all_tasks if t.task_id.startswith(args.task_id)]
            if len(prefix_matches) == 1:
                task = prefix_matches[0]
    if task is None:
        print(f"Error: task_id '{args.task_id}' not found.", file=sys.stderr)
        return 1

    if task.domain == TaskDomain.CODING:
        reward = _run_coding_task(task, args.strategy)
    else:
        reward = _run_sql_task(task, args.strategy)

    if args.json:
        print(reward.model_dump_json(indent=2))
        return 0

    print(f"Task:     {task.task_id} ({task.domain.value} / {task.difficulty}) - {task.title}")
    print(f"Strategy: {args.strategy}")
    print("-" * 64)
    print(f"Passed:             {reward.passed} (pass_rate={reward.pass_rate:.2%})")
    print(f"Total Reward:       {reward.total_reward:.4f}")
    print(f"  Outcome Reward:   {reward.outcome_reward:.4f}")
    print(f"  Format Reward:    {reward.format_reward:.4f}")
    print(f"  Step Bonus:       {reward.step_bonus:.4f}")
    print(f"  Efficiency Pen.:  {reward.efficiency_penalty:.4f}")
    print(f"  Overlong Pen.:    {reward.overlong_penalty:.4f}")
    print(f"  Security Pen.:    {reward.security_penalty:.4f}")
    if reward.verifier_details:
        print(f"Verifier Details:   {reward.verifier_details}")
    return 0


def cmd_vault_demo(args: argparse.Namespace) -> int:
    report = run_vault_demo()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["all_checks_passed"] else 1

    print("=== OpenSandbox Credential Vault Zero-Trust Security Audit ===")
    print(f"Overall Status: {'ALL CHECKS PASSED' if report['all_checks_passed'] else 'FAILED'}")
    print(f"Network Policy: default_action={report['policy_default_action']}")
    print("-" * 64)
    for name, details in report["checks"].items():
        status = "PASS" if details["passed"] else "FAIL"
        print(f"[{status}] {name}")
        for k, v in details.items():
            if k != "passed":
                print(f"       {k}: {v}")
    print("-" * 64)
    print("Structured Egress Audit Log:")
    print(json.dumps(report["egress_audit"], indent=2, ensure_ascii=False))
    return 0 if report["all_checks_passed"] else 1


def cmd_ablation(args: argparse.Namespace) -> int:
    steps = args.steps if args.steps is not None else (6 if args.quick else 20)
    print(f"Running 4-way RLVR ablation (steps={steps}, group_size={args.group_size}, seed={args.seed})...")
    result = _invoke_ablation_runner(
        steps=steps,
        group_size=args.group_size,
        seed=args.seed,
        quick=args.quick,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    summary = result.get("summary")
    if isinstance(summary, dict):
        print(
            f"{'ALGO':<8} {'PASS@1':>9} {'CODING':>9} {'SQL':>9} "
            f"{'REWARD':>9} {'ZERO-VAR':>10} {'RATIO_STD':>10} {'TOKENS':>8}"
        )
        print("-" * 79)
        for algo, m in summary.items():
            pass_r = m.get("final_pass_at_1", m.get("final_pass_rate", m.get("pass_rate", 0.0)))
            cod_r = m.get("coding_pass_at_1", m.get("final_coding_pass_rate", m.get("coding_pass_rate", 0.0)))
            sql_r = m.get("sql_pass_at_1", m.get("final_sql_pass_rate", m.get("sql_pass_rate", 0.0)))
            rew = m.get("final_avg_reward", m.get("final_mean_reward", m.get("mean_reward", 0.0)))
            zv = m.get("mean_zero_var_group_ratio", m.get("zero_var_group_ratio", 0.0))
            rstd = m.get("mean_ratio_std", m.get("ratio_std", 0.0))
            toks = m.get("avg_tokens", 0.0)
            print(
                f"{algo.upper():<8} {pass_r:>8.1%} {cod_r:>8.1%} {sql_r:>8.1%} "
                f"{rew:>9.3f} {zv:>9.1%} {rstd:>10.5f} {toks:>8.1f}"
            )
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False)[:1500])
    print("\nArtifacts written under outputs/ablation_metrics.json and outputs/ablation_report.md")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is not installed in this environment.")
        print("Install it with:  pip install uvicorn")
        print(f"Then launch with: uvicorn sandbox_rlvr.server:app --host {args.host} --port {args.port}")
        return 0

    print(f"Starting Sandbox-RLVR Workbench at http://{args.host}:{args.port}")
    uvicorn.run("sandbox_rlvr.server:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rlvr_cli.py",
        description="Sandbox-RLVR Agent CLI: tasks, isolated sandbox verifiers, Credential Vault demo, 4-way ablation & Workbench.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-tasks", help="List Coding & SQL benchmark tasks")
    p_list.add_argument("--domain", choices=["coding", "sql"], default=None)
    p_list.add_argument("--difficulty", choices=["easy", "medium", "hard"], default=None)
    p_list.add_argument("--json", action="store_true", help="Print JSON output")
    p_list.set_defaults(func=cmd_list_tasks)

    p_run = sub.add_parser("run-task", help="Run a task in isolated LocalSandbox and print RewardBreakdown")
    p_run.add_argument("--task-id", required=True, help="Task ID (e.g. coding_01 or sql_01)")
    p_run.add_argument(
        "--strategy",
        default="reference",
        help="Strategy to evaluate: 'reference' or candidate index 0..4",
    )
    p_run.add_argument("--json", action="store_true", help="Print JSON RewardBreakdown")
    p_run.set_defaults(func=cmd_run_task)

    p_vault = sub.add_parser("vault-demo", help="Run OpenSandbox Credential Vault zero-trust security demo")
    p_vault.add_argument("--json", action="store_true", help="Print JSON audit report")
    p_vault.set_defaults(func=cmd_vault_demo)

    p_abl = sub.add_parser("ablation", help="Run 4-way GRPO/DAPO/GSPO/OPD ablation on real sandbox tasks")
    p_abl.add_argument("--steps", type=int, default=None, help="Training steps per algorithm")
    p_abl.add_argument("--group-size", type=int, default=4, help="Group size G per task")
    p_abl.add_argument("--seed", type=int, default=42, help="Random seed")
    p_abl.add_argument("--quick", action="store_true", help="Fast smoke ablation run")
    p_abl.add_argument("--json", action="store_true", help="Print raw JSON output")
    p_abl.set_defaults(func=cmd_ablation)

    p_serve = sub.add_parser("serve", help="Start FastAPI Sandbox-RLVR Workbench")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=1955)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

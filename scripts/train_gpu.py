"""AutoDL / Dual-GPU PyTorch + LoRA RLVR training & evaluation entrypoint.

Supports:
  - `--dry-run`: CPU-safe validation (zero PyTorch import required)
  - `--eval-only`: Greedy Pass@1 baseline evaluation of the base model in real LocalSandbox
  - Full training: End-to-end 2x RTX 4090D disaggregated RLVR (GRPO / DAPO / GSPO / OPD)

Examples:
    python scripts/train_gpu.py --config configs/autodl_qwen_rlvr.yaml --dry-run
    python scripts/train_gpu.py --config configs/autodl_qwen_rlvr.yaml --eval-only --output-dir outputs/gpu_base
    python scripts/train_gpu.py --config configs/autodl_qwen_rlvr.yaml --algorithm gspo --output-dir outputs/gpu_gspo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sandbox_rlvr.envs import build_default_registry
from sandbox_rlvr.schemas import RLAlgorithmName
from sandbox_rlvr.training.torch_trainer import (
    TorchLoRARLVRTrainer,
    TorchRLVRConfig,
    is_gpu_stack_available,
)


def _load_yaml_config(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.is_absolute():
        candidate = REPO_ROOT / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    flat: dict[str, Any] = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            for sub_k, sub_v in v.items():
                flat[sub_k] = sub_v
        else:
            flat[k] = v
    return flat


def build_config_from_args(args: argparse.Namespace) -> TorchRLVRConfig:
    raw = _load_yaml_config(args.config)
    valid_fields = set(TorchRLVRConfig.model_fields.keys())
    filtered = {k: v for k, v in raw.items() if k in valid_fields}

    if args.model:
        filtered["model_name"] = args.model
    if args.teacher_model:
        filtered["teacher_model_name"] = args.teacher_model
    if args.algorithm:
        filtered["algorithm"] = RLAlgorithmName(args.algorithm.lower())
    if args.steps is not None:
        filtered["num_steps"] = args.steps
    if args.group_size is not None:
        filtered["group_size"] = args.group_size
    if args.tasks_per_step is not None:
        filtered["tasks_per_step"] = args.tasks_per_step
    if args.micro_batch_size is not None:
        filtered["micro_batch_size"] = args.micro_batch_size
    if args.output_dir:
        filtered["output_dir"] = args.output_dir
    if args.no_disagg:
        filtered["dual_gpu_disaggregated"] = False

    return TorchRLVRConfig(**filtered)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AutoDL / Dual-GPU PyTorch + LoRA RLVR Trainer (GRPO / DAPO / GSPO / OPD)"
    )
    parser.add_argument("--model", type=str, default=None, help="Model ID or local path")
    parser.add_argument("--teacher-model", type=str, default=None, help="Teacher model ID or local path for OPD")
    parser.add_argument("--algorithm", type=str, choices=["grpo", "dapo", "gspo", "opd"], default=None)
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--steps", type=int, default=None, help="Override total training steps")
    parser.add_argument("--group-size", type=int, default=None, help="Override rollout group size G")
    parser.add_argument("--tasks-per-step", type=int, default=None, help="Override tasks sampled per step")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="Override micro-batch size")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for logs & checkpoints")
    parser.add_argument("--no-disagg", action="store_true", help="Disable dual-GPU disaggregated rollout replica")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate base model Pass@1 on all 20 tasks and exit")
    parser.add_argument("--dry-run", action="store_true", help="Validate config & dataset without loading GPU weights")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = build_config_from_args(args)
    trainer = TorchLoRARLVRTrainer(config)
    plan = trainer.describe_plan()

    registry = build_default_registry()
    all_tasks = registry.list_tasks()
    plan["benchmark_tasks"] = len(all_tasks)

    if args.dry_run:
        print("=== Sandbox-RLVR GPU Training Plan (Dry Run) ===")
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    deps = is_gpu_stack_available()
    if not all(deps.values()):
        missing = [k for k, ok in deps.items() if not ok]
        print(
            f"[ERROR] Missing GPU dependencies: {', '.join(missing)}.\n"
            "Install on a CUDA machine via `pip install -e '.[gpu]'` or run with `--dry-run`.\n"
            "For CPU-only 4-way RLVR ablation, run `python scripts/run_ablation.py`.",
            file=sys.stderr,
        )
        return 1

    print(f"[INFO] Setting up TorchLoRARLVRTrainer ({config.model_name}, algo={config.algorithm.value})...", flush=True)
    trainer.setup()
    print(
        f"[INFO] Ready: num_gpus={trainer.num_gpus}, trainer_device={trainer.device}, "
        f"aux_device={trainer.aux_device}, rollout_replica={trainer.rollout_model is not None}, "
        f"teacher_loaded={trainer.teacher_model is not None}",
        flush=True,
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        print(f"[INFO] Running Base Model greedy Pass@1 evaluation on {len(all_tasks)} sandbox tasks...", flush=True)
        eval_res = trainer.evaluate_tasks(all_tasks, use_base_model=True)
        summary = {
            "algorithm": "base",
            "model_name": config.model_name,
            "num_gpus": trainer.num_gpus,
            "final_eval": eval_res,
        }
        (out_dir / "eval_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"[BASE EVAL] Pass@1={eval_res['pass_at_1']*100:.1f}% "
            f"(Coding={eval_res['coding_pass_at_1']*100:.1f}%, SQL={eval_res['sql_pass_at_1']*100:.1f}%), "
            f"MeanReward={eval_res['mean_reward']:.3f}, AvgTokens={eval_res['avg_tokens']:.1f}",
            flush=True,
        )
        return 0

    summary = trainer.run_training(train_tasks=all_tasks, eval_tasks=all_tasks)
    ev = summary["final_eval"]
    print(
        f"[DONE {config.algorithm.value.upper()}] Final Pass@1={ev['pass_at_1']*100:.1f}% "
        f"(Coding={ev['coding_pass_at_1']*100:.1f}%, SQL={ev['sql_pass_at_1']*100:.1f}%), "
        f"MeanReward={ev['mean_reward']:.3f}, AvgTokens={ev['avg_tokens']:.1f}, "
        f"Elapsed={summary['elapsed_seconds']}s -> {out_dir / 'eval_summary.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

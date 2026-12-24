"""CLI runner for the 4-way local RLVR ablation (GRPO vs DAPO vs GSPO vs OPD).

Executes real Python code and real SQLite queries inside isolated LocalSandbox
instances across the 20 Coding + SQL benchmark tasks and writes:
  - outputs/ablation_metrics.json
  - outputs/ablation_report.md

Examples:
    python scripts/run_ablation.py --quick
    python scripts/run_ablation.py --steps 15 --group-size 4 --seed 42
    python scripts/run_ablation.py --algorithms grpo dapo gspo opd --steps 12
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sandbox_rlvr.training.ablation_runner import format_ablation_report, run_ablation


def _load_ablation_config(config_path: str | None) -> dict[str, Any]:
    if not config_path:
        return {}
    path = Path(config_path)
    if not path.is_absolute():
        candidate = REPO_ROOT / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"Ablation config file not found: {config_path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run reproducible 4-way RLVR ablation (GRPO / DAPO / GSPO / OPD) in real sandboxes."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file (e.g. configs/local_ablation.yaml)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Training steps per algorithm (default: 12 or config rollout.steps; overridden if --quick)",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=None,
        help="Rollout group size G per task (default: 4 or config rollout.group_size)",
    )
    parser.add_argument(
        "--tasks-per-step",
        type=int,
        default=None,
        help="Number of balanced tasks sampled per step (default: 8 or config dataset.tasks_per_step)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic random seed (default: 42 or config experiment.seed)",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=["grpo", "dapo", "gspo", "opd"],
        default=None,
        help="Subset of algorithms to compare (default: grpo dapo gspo opd)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for ablation_metrics.json and ablation_report.md",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        help="Max concurrent sandbox workers (default: 8 or config rollout.max_concurrency)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke-test mode (5 steps, 6 tasks/step)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce per-step stdout logging",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = _load_ablation_config(args.config)
    exp_cfg = cfg.get("experiment", {}) if isinstance(cfg.get("experiment"), dict) else {}
    ds_cfg = cfg.get("dataset", {}) if isinstance(cfg.get("dataset"), dict) else {}
    roll_cfg = cfg.get("rollout", {}) if isinstance(cfg.get("rollout"), dict) else {}

    cfg_steps = int(roll_cfg.get("steps", 12))
    cfg_quick_steps = int(roll_cfg.get("quick_steps", 5))
    cfg_group_size = int(roll_cfg.get("group_size", 4))
    cfg_tasks_per_step = int(ds_cfg.get("tasks_per_step", 8))
    cfg_seed = int(exp_cfg.get("seed", 42))
    cfg_algorithms = cfg.get("algorithms") or ["grpo", "dapo", "gspo", "opd"]
    cfg_output_dir = exp_cfg.get("output_dir") or str(REPO_ROOT / "outputs")
    cfg_max_concurrency = int(roll_cfg.get("max_concurrency", 8))

    if args.quick:
        steps = args.steps if args.steps is not None else cfg_quick_steps
        tasks_per_step = args.tasks_per_step if args.tasks_per_step is not None else 6
    else:
        steps = args.steps if args.steps is not None else cfg_steps
        tasks_per_step = args.tasks_per_step if args.tasks_per_step is not None else cfg_tasks_per_step

    group_size = args.group_size if args.group_size is not None else cfg_group_size
    seed = args.seed if args.seed is not None else cfg_seed
    algorithms = args.algorithms if args.algorithms is not None else list(cfg_algorithms)
    max_concurrency = args.max_concurrency if args.max_concurrency is not None else cfg_max_concurrency

    output_dir_raw = args.output_dir if args.output_dir is not None else cfg_output_dir
    out_path = Path(output_dir_raw)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    results = run_ablation(
        algorithms=algorithms,
        steps=steps,
        group_size=group_size,
        tasks_per_step=tasks_per_step,
        seed=seed,
        output_dir=out_path,
        max_concurrency=max_concurrency,
        verbose=not args.quiet,
    )

    if not args.quiet:
        print("\n" + format_ablation_report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

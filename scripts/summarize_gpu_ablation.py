"""Aggregate GPU eval_summary.json files into outputs/gpu_ablation_report.md."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_BASE = ROOT / "outputs" / "gpu_runs"
REPORT_PATH = ROOT / "outputs" / "gpu_ablation_report.md"


def main() -> int:
    order = ["base", "grpo", "dapo", "gspo", "opd"]
    rows = []
    for name in order:
        p = OUT_BASE / name / "eval_summary.json"
        if not p.exists():
            continue
        rows.append((name, json.loads(p.read_text(encoding="utf-8"))))

    if not rows:
        print("No GPU eval_summary.json found under", OUT_BASE)
        return 1

    lines = [
        "# Sandbox-RLVR Dual-GPU (2x RTX 4090D) Real Qwen2.5-Coder Ablation Report",
        "",
        "Real GPU post-training comparison of **Base**, **GRPO**, **DAPO**, **GSPO**, and **OPD** "
        "(Student: `Qwen2.5-Coder-1.5B-Instruct`, OPD Teacher: `Qwen2.5-Coder-7B-Instruct`) "
        "on 20 executable Python Coding & SQLite SQL tasks in isolated `LocalSandbox`.",
        "",
        "| Run | Pass@1 (All 20) | Coding Pass@1 | SQL Pass@1 | Mean Reward | Eval Avg Tokens | Zero-Var Ratio | Mean KL | Elapsed (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, data in rows:
        ev = data["final_eval"]
        ts = data.get("train_summary", {})
        zv = f"{ts['avg_zero_var_group_ratio']*100:.1f}%" if "avg_zero_var_group_ratio" in ts else "-"
        kl = f"{ts['avg_kl']:.4f}" if "avg_kl" in ts else "-"
        el = f"{data.get('elapsed_seconds', 0):.1f}" if name != "base" else "-"
        lines.append(
            f"| **{name.upper()}** | **{ev['pass_at_1']*100:.1f}%** ({ev['passed_count']}/{ev['total_tasks']}) "
            f"| {ev['coding_pass_at_1']*100:.1f}% | {ev['sql_pass_at_1']*100:.1f}% "
            f"| {ev['mean_reward']:.3f} | {ev['avg_tokens']:.1f} | {zv} | {kl} | {el} |"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote GPU ablation report -> {REPORT_PATH}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

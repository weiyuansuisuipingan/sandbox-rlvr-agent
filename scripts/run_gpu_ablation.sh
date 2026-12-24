#!/usr/bin/env bash
set -euo pipefail

# End-to-end 2x RTX 4090D AutoDL GPU RLVR Ablation Script
# Runs: ModelScope download -> pytest -> Base Eval -> GRPO -> DAPO -> GSPO -> OPD -> Summary Report

export USE_HUB_KERNELS=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

MODEL_ROOT="${MODEL_ROOT:-/root/autodl-tmp/models}"
STUDENT_DIR="$MODEL_ROOT/Qwen2.5-Coder-1.5B-Instruct"
TEACHER_DIR="$MODEL_ROOT/Qwen2.5-Coder-7B-Instruct"
STEPS="${STEPS:-16}"
GROUP_SIZE="${GROUP_SIZE:-4}"
TASKS_PER_STEP="${TASKS_PER_STEP:-4}"

echo "=== [0/7] Hardware Check ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo "=== [1/7] Downloading Qwen2.5-Coder-1.5B & 7B via ModelScope ==="
mkdir -p "$MODEL_ROOT"
python3 - <<PY
from pathlib import Path
from modelscope import snapshot_download

s_dir = Path("$STUDENT_DIR")
if not (s_dir / "config.json").exists():
    print("Downloading Qwen/Qwen2.5-Coder-1.5B-Instruct ...")
    snapshot_download("Qwen/Qwen2.5-Coder-1.5B-Instruct", local_dir=str(s_dir))
else:
    print("Student model already cached:", s_dir)

t_dir = Path("$TEACHER_DIR")
if not (t_dir / "config.json").exists():
    print("Downloading Qwen/Qwen2.5-Coder-7B-Instruct ...")
    snapshot_download("Qwen/Qwen2.5-Coder-7B-Instruct", local_dir=str(t_dir))
else:
    print("Teacher model already cached:", t_dir)
PY

echo "=== [2/7] Running Unit Tests (pytest -v) ==="
python3 -m pytest -v

echo "=== [3/7] Base Model Greedy Pass@1 Evaluation ==="
python3 scripts/train_gpu.py \
  --config configs/autodl_qwen_rlvr.yaml \
  --model "$STUDENT_DIR" \
  --eval-only \
  --output-dir outputs/gpu_runs/base

for ALGO in grpo dapo gspo; do
  echo "=== [RLVR] Running ${ALGO^^} (2x 4090D Disaggregated Rollout + Train) ==="
  python3 scripts/train_gpu.py \
    --config configs/autodl_qwen_rlvr.yaml \
    --model "$STUDENT_DIR" \
    --algorithm "$ALGO" \
    --steps "$STEPS" \
    --group-size "$GROUP_SIZE" \
    --tasks-per-step "$TASKS_PER_STEP" \
    --output-dir "outputs/gpu_runs/$ALGO"
done

echo "=== [RLVR] Running OPD (cuda:0 1.5B Student + cuda:1 7B Teacher) ==="
python3 scripts/train_gpu.py \
  --config configs/autodl_qwen_rlvr.yaml \
  --model "$STUDENT_DIR" \
  --teacher-model "$TEACHER_DIR" \
  --algorithm opd \
  --steps "$STEPS" \
  --group-size "$GROUP_SIZE" \
  --tasks-per-step "$TASKS_PER_STEP" \
  --output-dir outputs/gpu_runs/opd

echo "=== [7/7] Generating GPU Ablation Summary Report ==="
python3 scripts/summarize_gpu_ablation.py

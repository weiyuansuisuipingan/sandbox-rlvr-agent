"""Training engine: NumPy policy, async rollout orchestrator, ablation runner, and PyTorch LoRA trainer."""

from sandbox_rlvr.training.ablation_runner import (
    format_ablation_report,
    run_ablation,
    run_single_algorithm,
)
from sandbox_rlvr.training.async_rollout import (
    AsyncRolloutOrchestrator,
    RolloutBatch,
    build_default_rollout_vault,
)
from sandbox_rlvr.training.numpy_policy import (
    DifferentiableAgentPolicy,
    TeacherAgentPolicy,
    extract_task_features,
    synthesize_strategy_token_ids,
)
from sandbox_rlvr.training.torch_trainer import (
    TorchLoRARLVRTrainer,
    TorchRLVRConfig,
    compute_torch_rlvr_loss,
    is_gpu_stack_available,
    is_torch_available,
)

__all__ = [
    "AsyncRolloutOrchestrator",
    "DifferentiableAgentPolicy",
    "RolloutBatch",
    "TeacherAgentPolicy",
    "TorchLoRARLVRTrainer",
    "TorchRLVRConfig",
    "build_default_rollout_vault",
    "compute_torch_rlvr_loss",
    "extract_task_features",
    "format_ablation_report",
    "is_gpu_stack_available",
    "is_torch_available",
    "run_ablation",
    "run_single_algorithm",
    "synthesize_strategy_token_ids",
]

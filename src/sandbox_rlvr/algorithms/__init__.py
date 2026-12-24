"""RLVR post-training algorithms: GRPO, DAPO, GSPO, and On-Policy Distillation (OPD)."""

from sandbox_rlvr.algorithms.dapo import (
    compute_overlong_penalty,
    dapo_loss_and_grads,
    dynamic_sample_filter,
)
from sandbox_rlvr.algorithms.grpo import (
    LogProbsFn,
    RLVRStepOutput,
    compute_group_advantages,
    group_trajectories_by_task,
    grpo_loss_and_grads,
    schulman_k3_kl_and_grad,
)
from sandbox_rlvr.algorithms.gspo import (
    compute_ratio_variance_comparison,
    compute_sequence_importance_ratio,
    gspo_loss_and_grads,
)
from sandbox_rlvr.algorithms.losses import compute_rlvr_step
from sandbox_rlvr.algorithms.opd import (
    compute_opd_token_advantages,
    opd_loss_and_grads,
)

__all__ = [
    "LogProbsFn",
    "RLVRStepOutput",
    "compute_group_advantages",
    "compute_opd_token_advantages",
    "compute_overlong_penalty",
    "compute_ratio_variance_comparison",
    "compute_rlvr_step",
    "compute_sequence_importance_ratio",
    "dapo_loss_and_grads",
    "dynamic_sample_filter",
    "group_trajectories_by_task",
    "grpo_loss_and_grads",
    "gspo_loss_and_grads",
    "opd_loss_and_grads",
    "schulman_k3_kl_and_grad",
]

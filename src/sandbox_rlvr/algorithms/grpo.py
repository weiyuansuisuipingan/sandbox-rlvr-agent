"""Vanilla GRPO (Group Relative Policy Optimization) — DeepSeekMath / DeepSeek-R1.

Implements:
- Group-relative advantage normalization with zero-variance group detection.
- Token-level importance sampling ratio r_{i,t} = exp(logp_{i,t} - old_logp_{i,t}).
- Symmetric PPO clipping [1 - eps, 1 + eps].
- Sample-level (trajectory-averaged) loss normalization.
- Schulman k3 unbiased non-negative KL penalty against reference policy.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from sandbox_rlvr.schemas import RLHyperParams, Trajectory


LogProbsFn = Callable[[Trajectory], np.ndarray]


@dataclass
class RLVRStepOutput:
    """Unified output returned by every RLVR algorithm step."""

    algorithm: str
    loss: float
    token_grads: dict[str, np.ndarray]
    advantages: dict[str, np.ndarray]
    clip_fraction: float
    mean_kl: float
    mean_ratio_std: float
    zero_var_group_ratio: float
    active_group_ratio: float
    active_tokens: int
    active_trajectories: int
    extra_metrics: dict[str, float] = field(default_factory=dict)


def group_trajectories_by_task(
    trajectories: Sequence[Trajectory],
) -> dict[str, list[Trajectory]]:
    """Group trajectories by task_id preserving insertion order."""
    groups: dict[str, list[Trajectory]] = defaultdict(list)
    for traj in trajectories:
        groups[traj.task_id].append(traj)
    return dict(groups)


def compute_group_advantages(
    rewards: np.ndarray,
    eps: float = 1e-8,
    zero_var_tol: float = 1e-6,
) -> tuple[np.ndarray, bool]:
    """Compute group-normalized advantages A_i = (R_i - mean(R)) / (std(R) + eps).

    Returns:
        (advantages, is_zero_variance)
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.size == 0:
        return np.zeros(0, dtype=np.float64), True
    std = float(np.std(r))
    if std < zero_var_tol:
        return np.zeros_like(r, dtype=np.float64), True
    mean = float(np.mean(r))
    advantages = (r - mean) / (std + eps)
    return advantages, False


def schulman_k3_kl_and_grad(
    logp: np.ndarray,
    ref_logp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Schulman k3 KL estimator and its derivative w.r.t. logp.

    k3 = exp(ref_logp - logp) - (ref_logp - logp) - 1  (always >= 0)
    d(k3)/d(logp) = 1 - exp(ref_logp - logp)
    """
    delta = np.clip(ref_logp - logp, -20.0, 20.0)
    exp_delta = np.exp(delta)
    kl = exp_delta - delta - 1.0
    grad_logp = 1.0 - exp_delta
    return kl, grad_logp


def grpo_loss_and_grads(
    trajectories: Sequence[Trajectory],
    current_logprobs_fn: LogProbsFn,
    ref_logprobs_fn: LogProbsFn | None,
    hparams: RLHyperParams,
) -> RLVRStepOutput:
    """Compute Vanilla GRPO loss and analytical per-token dL/d(logp) gradients.

    In Vanilla GRPO:
    - Zero-variance groups are retained with A_i = 0 (causing gradient dilution).
    - Token-level ratio r_{i,t} = exp(logp_{i,t} - old_logp_{i,t}).
    - Symmetric clipping [1 - eps, 1 + eps] using hparams.clip_eps_low.
    - Sample-level mean: (1 / N) * sum_i (1 / T_i) * sum_t (...)
    - Schulman k3 KL penalty scaled by hparams.kl_beta.
    """
    if not trajectories:
        return RLVRStepOutput(
            algorithm="grpo",
            loss=0.0,
            token_grads={},
            advantages={},
            clip_fraction=0.0,
            mean_kl=0.0,
            mean_ratio_std=0.0,
            zero_var_group_ratio=0.0,
            active_group_ratio=0.0,
            active_tokens=0,
            active_trajectories=0,
        )

    groups = group_trajectories_by_task(trajectories)
    traj_advantages: dict[str, float] = {}
    zero_var_groups = 0

    for _task_id, group in groups.items():
        rewards = np.array([t.reward.total_reward for t in group], dtype=np.float64)
        advs, is_zero_var = compute_group_advantages(rewards)
        if is_zero_var:
            zero_var_groups += 1
        for traj, adv in zip(group, advs):
            traj_advantages[traj.trajectory_id] = float(adv)

    n_groups = max(1, len(groups))
    zero_var_ratio = zero_var_groups / n_groups
    active_group_ratio = 1.0 - zero_var_ratio

    n_trajs = len(trajectories)
    eps = float(hparams.clip_eps_low)
    kl_beta = float(hparams.kl_beta)

    total_loss = 0.0
    token_grads: dict[str, np.ndarray] = {}
    adv_arrays: dict[str, np.ndarray] = {}
    all_ratios: list[np.ndarray] = []
    all_kls: list[np.ndarray] = []
    clipped_count = 0
    total_token_count = 0

    for traj in trajectories:
        logp = np.asarray(current_logprobs_fn(traj), dtype=np.float64)
        t_len = logp.size
        if t_len == 0:
            token_grads[traj.trajectory_id] = np.zeros(0, dtype=np.float64)
            adv_arrays[traj.trajectory_id] = np.zeros(0, dtype=np.float64)
            continue

        if len(traj.old_logprobs) == t_len:
            old_logp = np.asarray(traj.old_logprobs, dtype=np.float64)
        else:
            old_logp = logp.copy()

        adv = traj_advantages[traj.trajectory_id]
        adv_vec = np.full(t_len, adv, dtype=np.float64)
        adv_arrays[traj.trajectory_id] = adv_vec

        log_ratio = np.clip(logp - old_logp, -20.0, 20.0)
        ratio = np.exp(log_ratio)
        ratio_clipped = np.clip(ratio, 1.0 - eps, 1.0 + eps)

        surr1 = ratio * adv
        surr2 = ratio_clipped * adv
        pg_obj = np.minimum(surr1, surr2)

        # Clipped where surr2 strictly smaller than surr1
        is_clipped = surr2 < surr1
        clipped_count += int(np.sum(is_clipped))
        total_token_count += t_len
        all_ratios.append(ratio)

        # Sample-level normalization: 1 / (N * T_i)
        scale = 1.0 / (n_trajs * t_len)
        pg_loss_i = -float(np.mean(pg_obj))
        grad_pg = np.where(is_clipped, 0.0, -ratio * adv) * scale

        kl_loss_i = 0.0
        grad_kl = np.zeros(t_len, dtype=np.float64)
        if ref_logprobs_fn is not None:
            ref_logp = np.asarray(ref_logprobs_fn(traj), dtype=np.float64)
            if ref_logp.size == t_len:
                kl_vec, dkl_dlogp = schulman_k3_kl_and_grad(logp, ref_logp)
                all_kls.append(kl_vec)
                if kl_beta > 0.0:
                    kl_loss_i = kl_beta * float(np.mean(kl_vec))
                    grad_kl = (kl_beta * scale) * dkl_dlogp

        total_loss += (pg_loss_i + kl_loss_i) / n_trajs
        token_grads[traj.trajectory_id] = grad_pg + grad_kl

    concat_ratios = np.concatenate(all_ratios) if all_ratios else np.array([1.0])
    mean_ratio_std = float(np.std(concat_ratios))
    mean_kl = float(np.mean(np.concatenate(all_kls))) if all_kls else 0.0
    clip_fraction = clipped_count / max(1, total_token_count)

    return RLVRStepOutput(
        algorithm="grpo",
        loss=float(total_loss),
        token_grads=token_grads,
        advantages=adv_arrays,
        clip_fraction=float(clip_fraction),
        mean_kl=mean_kl,
        mean_ratio_std=mean_ratio_std,
        zero_var_group_ratio=float(zero_var_ratio),
        active_group_ratio=float(active_group_ratio),
        active_tokens=total_token_count,
        active_trajectories=n_trajs,
        extra_metrics={
            "token_ratio_std": mean_ratio_std,
            "mean_ratio": float(np.mean(concat_ratios)),
        },
    )

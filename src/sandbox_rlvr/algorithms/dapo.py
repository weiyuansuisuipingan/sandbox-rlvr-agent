"""DAPO (Decoupled Clip and Dynamic sAmpling Policy Optimization) — ByteDance Seed.

Implements the four core DAPO improvements over Vanilla GRPO:
1. Overlong Reward Shaping: soft linear length penalty in [-1.0, 0.0].
2. Dynamic Sampling Filter: drops zero-variance groups (all pass or all fail).
3. Clip-Higher (Asymmetric Clipping): [1 - eps_low, 1 + eps_high] with eps_high > eps_low.
4. Token-Level Policy Gradient Loss: normalizes over total active tokens sum_i |o_i|
   rather than averaging per trajectory first, eliminating length bias.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from sandbox_rlvr.algorithms.grpo import (
    LogProbsFn,
    RLVRStepOutput,
    compute_group_advantages,
    group_trajectories_by_task,
    schulman_k3_kl_and_grad,
)
from sandbox_rlvr.schemas import RLHyperParams, Trajectory


def compute_overlong_penalty(
    token_length: int,
    overlong_threshold: int = 320,
    overlong_max_len: int = 480,
) -> float:
    """Compute DAPO soft overlong reward shaping penalty in [-1.0, 0.0].

    - token_length <= overlong_threshold: 0.0
    - token_length >= overlong_max_len: -1.0
    - otherwise: linear interpolation -(L - L_thresh) / (L_max - L_thresh)
    """
    if token_length <= overlong_threshold:
        return 0.0
    if token_length >= overlong_max_len:
        return -1.0
    span = max(1, overlong_max_len - overlong_threshold)
    return -float(token_length - overlong_threshold) / float(span)


def _shaped_reward(traj: Trajectory, hparams: RLHyperParams) -> float:
    """Return reward with full DAPO [-1.0, 0.0] overlong shaping applied (no double-counting)."""
    unshaped = float(traj.reward.total_reward) - float(traj.reward.overlong_penalty)
    t_len = traj.total_tokens if traj.total_tokens > 0 else len(traj.token_ids)
    penalty = compute_overlong_penalty(
        t_len,
        overlong_threshold=hparams.overlong_threshold,
        overlong_max_len=hparams.overlong_max_len,
    )
    return unshaped + penalty


def dynamic_sample_filter(
    trajectories: Sequence[Trajectory],
    hparams: RLHyperParams,
    zero_var_tol: float = 1e-6,
) -> tuple[list[Trajectory], dict[str, float], float, float]:
    """Filter out zero-variance groups (all identical rewards).

    Returns:
        (active_trajectories, traj_advantages, zero_var_group_ratio, active_group_ratio)
    """
    groups = group_trajectories_by_task(trajectories)
    if not groups:
        return [], {}, 0.0, 0.0

    active_trajs: list[Trajectory] = []
    traj_advantages: dict[str, float] = {}
    zero_var_groups = 0

    for _task_id, group in groups.items():
        rewards = np.array([_shaped_reward(t, hparams) for t in group], dtype=np.float64)
        advs, is_zero_var = compute_group_advantages(rewards, zero_var_tol=zero_var_tol)
        if is_zero_var:
            zero_var_groups += 1
            if not hparams.dynamic_sampling:
                for traj in group:
                    active_trajs.append(traj)
                    traj_advantages[traj.trajectory_id] = 0.0
            continue
        for traj, adv in zip(group, advs):
            active_trajs.append(traj)
            traj_advantages[traj.trajectory_id] = float(adv)

    n_groups = len(groups)
    zero_var_ratio = zero_var_groups / n_groups
    active_group_ratio = 1.0 - zero_var_ratio
    return active_trajs, traj_advantages, float(zero_var_ratio), float(active_group_ratio)


def dapo_loss_and_grads(
    trajectories: Sequence[Trajectory],
    current_logprobs_fn: LogProbsFn,
    ref_logprobs_fn: LogProbsFn | None,
    hparams: RLHyperParams,
    apply_kl: bool = False,
) -> RLVRStepOutput:
    """Compute exact DAPO loss and per-token dL/d(logp) gradients.

    DAPO drops zero-variance groups via dynamic_sample_filter, applies asymmetric
    Clip-Higher [1 - clip_eps_low, 1 + clip_eps_high], and normalizes the policy
    gradient loss across total active tokens sum_i |o_i|.
    Per the DAPO paper, KL penalty is omitted from the loss by default (apply_kl=False)
    while mean_kl is still tracked against ref_logprobs_fn for diagnostics.
    """
    if not trajectories:
        return RLVRStepOutput(
            algorithm="dapo",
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

    active_trajs, traj_advantages, zero_var_ratio, active_group_ratio = dynamic_sample_filter(
        trajectories, hparams
    )

    # Pre-initialize zero grads for dropped trajectories
    token_grads: dict[str, np.ndarray] = {}
    adv_arrays: dict[str, np.ndarray] = {}
    active_ids = {t.trajectory_id for t in active_trajs}

    logp_cache: dict[str, np.ndarray] = {}
    total_active_tokens = 0
    for traj in active_trajs:
        lp = np.asarray(current_logprobs_fn(traj), dtype=np.float64)
        logp_cache[traj.trajectory_id] = lp
        total_active_tokens += lp.size

    for traj in trajectories:
        if traj.trajectory_id not in active_ids:
            t_len = len(traj.token_ids)
            token_grads[traj.trajectory_id] = np.zeros(t_len, dtype=np.float64)
            adv_arrays[traj.trajectory_id] = np.zeros(t_len, dtype=np.float64)

    if total_active_tokens == 0:
        return RLVRStepOutput(
            algorithm="dapo",
            loss=0.0,
            token_grads=token_grads,
            advantages=adv_arrays,
            clip_fraction=0.0,
            mean_kl=0.0,
            mean_ratio_std=0.0,
            zero_var_group_ratio=zero_var_ratio,
            active_group_ratio=active_group_ratio,
            active_tokens=0,
            active_trajectories=0,
        )

    eps_low = float(hparams.clip_eps_low)
    eps_high = float(hparams.clip_eps_high)
    kl_beta = float(hparams.kl_beta) if apply_kl else 0.0
    inv_tokens = 1.0 / float(total_active_tokens)

    total_pg_loss = 0.0
    total_kl_loss = 0.0
    all_ratios: list[np.ndarray] = []
    all_kls: list[np.ndarray] = []
    clipped_count = 0
    clipped_high_count = 0
    clipped_low_count = 0

    for traj in active_trajs:
        logp = logp_cache[traj.trajectory_id]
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
        adv_arrays[traj.trajectory_id] = np.full(t_len, adv, dtype=np.float64)

        log_ratio = np.clip(logp - old_logp, -20.0, 20.0)
        ratio = np.exp(log_ratio)
        ratio_clipped = np.clip(ratio, 1.0 - eps_low, 1.0 + eps_high)

        surr1 = ratio * adv
        surr2 = ratio_clipped * adv
        pg_obj = np.minimum(surr1, surr2)

        is_clipped = surr2 < surr1
        clipped_count += int(np.sum(is_clipped))
        clipped_high_count += int(np.sum((adv > 0.0) & (ratio > 1.0 + eps_high)))
        clipped_low_count += int(np.sum((adv < 0.0) & (ratio < 1.0 - eps_low)))
        all_ratios.append(ratio)

        # Token-level normalization across ALL active tokens
        total_pg_loss += -float(np.sum(pg_obj)) * inv_tokens
        grad_pg = np.where(is_clipped, 0.0, -ratio * adv) * inv_tokens

        grad_kl = np.zeros(t_len, dtype=np.float64)
        if ref_logprobs_fn is not None:
            ref_logp = np.asarray(ref_logprobs_fn(traj), dtype=np.float64)
            if ref_logp.size == t_len:
                kl_vec, dkl_dlogp = schulman_k3_kl_and_grad(logp, ref_logp)
                all_kls.append(kl_vec)
                if kl_beta > 0.0:
                    total_kl_loss += kl_beta * float(np.sum(kl_vec)) * inv_tokens
                    grad_kl = (kl_beta * inv_tokens) * dkl_dlogp

        token_grads[traj.trajectory_id] = grad_pg + grad_kl

    concat_ratios = np.concatenate(all_ratios) if all_ratios else np.array([1.0])
    mean_ratio_std = float(np.std(concat_ratios))
    mean_kl = float(np.mean(np.concatenate(all_kls))) if all_kls else 0.0
    clip_fraction = clipped_count / max(1, total_active_tokens)

    return RLVRStepOutput(
        algorithm="dapo",
        loss=float(total_pg_loss + total_kl_loss),
        token_grads=token_grads,
        advantages=adv_arrays,
        clip_fraction=float(clip_fraction),
        mean_kl=mean_kl,
        mean_ratio_std=mean_ratio_std,
        zero_var_group_ratio=zero_var_ratio,
        active_group_ratio=active_group_ratio,
        active_tokens=total_active_tokens,
        active_trajectories=len(active_trajs),
        extra_metrics={
            "token_ratio_std": mean_ratio_std,
            "clip_high_fraction": clipped_high_count / max(1, total_active_tokens),
            "clip_low_fraction": clipped_low_count / max(1, total_active_tokens),
        },
    )

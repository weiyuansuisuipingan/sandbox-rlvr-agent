"""Thinking Machines On-Policy Distillation (OPD).

Implements dense token-level reverse-KL advantage estimation on student-sampled
trajectories, optionally blended with sparse RLVR outcome group advantages:
    A_opd_t = log pi_teacher(y_t | x, y_<t) - log pi_student(y_t | x, y_<t)
    A_t     = (1 - w) * A_opd_t + w * A_outcome
where w = hparams.opd_outcome_weight in [0, 1].

Key advantage over sparse RLVR (GRPO / DAPO / GSPO):
Even when an entire group has zero outcome variance (e.g. all attempts fail on a
hard task), every token still receives non-zero dense distillation credit assignment!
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


def compute_opd_token_advantages(
    student_logprobs: np.ndarray,
    teacher_logprobs: np.ndarray,
    outcome_advantage: float = 0.0,
    outcome_weight: float = 0.35,
    advantage_clip: float = 5.0,
) -> np.ndarray:
    """Compute per-token OPD reverse-KL advantages optionally blended with RLVR outcome.

    A_opd_t = teacher_logp_t - student_logp_t   (negative reverse KL per token)
    A_t = (1 - outcome_weight) * A_opd_t + outcome_weight * outcome_advantage
    """
    s_lp = np.asarray(student_logprobs, dtype=np.float64)
    t_lp = np.asarray(teacher_logprobs, dtype=np.float64)
    if s_lp.size == 0:
        return np.zeros(0, dtype=np.float64)

    reverse_kl_adv = np.clip(t_lp - s_lp, -advantage_clip, advantage_clip)
    w = float(np.clip(outcome_weight, 0.0, 1.0))
    if w == 0.0:
        return reverse_kl_adv
    return (1.0 - w) * reverse_kl_adv + w * float(outcome_advantage)


def opd_loss_and_grads(
    trajectories: Sequence[Trajectory],
    current_logprobs_fn: LogProbsFn,
    ref_logprobs_fn: LogProbsFn | None,
    hparams: RLHyperParams,
) -> RLVRStepOutput:
    """Compute On-Policy Distillation loss and dense per-token dL/d(logp) gradients.

    Uses stop-gradient token advantages A_t with token-level importance ratio
    r_{i,t} = exp(logp_{i,t} - old_logp_{i,t}) clipped to [1 - eps_low, 1 + eps_high],
    normalized across all active tokens.
    """
    if not trajectories:
        return RLVRStepOutput(
            algorithm="opd",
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

    # Compute outcome advantages for blending & zero-variance tracking
    groups = group_trajectories_by_task(trajectories)
    outcome_advantages: dict[str, float] = {}
    zero_var_groups = 0
    for _task_id, group in groups.items():
        rewards = np.array([t.reward.total_reward for t in group], dtype=np.float64)
        advs, is_zero_var = compute_group_advantages(rewards)
        if is_zero_var:
            zero_var_groups += 1
        for traj, adv in zip(group, advs):
            outcome_advantages[traj.trajectory_id] = float(adv)

    n_groups = max(1, len(groups))
    zero_var_ratio = zero_var_groups / n_groups
    # OPD keeps ALL groups active because teacher provides dense token-level signal
    # even when outcome variance is zero!
    active_group_ratio = 1.0

    logp_cache: dict[str, np.ndarray] = {}
    total_tokens = 0
    for traj in trajectories:
        lp = np.asarray(current_logprobs_fn(traj), dtype=np.float64)
        logp_cache[traj.trajectory_id] = lp
        total_tokens += lp.size

    if total_tokens == 0:
        return RLVRStepOutput(
            algorithm="opd",
            loss=0.0,
            token_grads={t.trajectory_id: np.zeros(0, dtype=np.float64) for t in trajectories},
            advantages={t.trajectory_id: np.zeros(0, dtype=np.float64) for t in trajectories},
            clip_fraction=0.0,
            mean_kl=0.0,
            mean_ratio_std=0.0,
            zero_var_group_ratio=float(zero_var_ratio),
            active_group_ratio=1.0,
            active_tokens=0,
            active_trajectories=0,
        )

    eps_low = float(hparams.clip_eps_low)
    eps_high = float(hparams.clip_eps_high)
    outcome_weight = float(hparams.opd_outcome_weight)
    inv_tokens = 1.0 / float(total_tokens)

    total_loss = 0.0
    token_grads: dict[str, np.ndarray] = {}
    adv_arrays: dict[str, np.ndarray] = {}
    all_ratios: list[np.ndarray] = []
    all_kls: list[np.ndarray] = []
    all_teacher_kls: list[np.ndarray] = []
    clipped_count = 0

    for traj in trajectories:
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

        if len(traj.teacher_logprobs) == t_len:
            teacher_logp = np.asarray(traj.teacher_logprobs, dtype=np.float64)
        else:
            # Fallback if teacher logprobs absent: rely on outcome advantage
            teacher_logp = logp.copy()

        # Stop-gradient dense per-token advantage
        adv_vec = compute_opd_token_advantages(
            student_logprobs=logp,
            teacher_logprobs=teacher_logp,
            outcome_advantage=outcome_advantages[traj.trajectory_id],
            outcome_weight=outcome_weight,
        )
        adv_arrays[traj.trajectory_id] = adv_vec

        # Reverse KL to teacher (k3 non-negative estimator for telemetry)
        teacher_kl, _ = schulman_k3_kl_and_grad(logp, teacher_logp)
        all_teacher_kls.append(teacher_kl)

        log_ratio = np.clip(logp - old_logp, -20.0, 20.0)
        ratio = np.exp(log_ratio)
        ratio_clipped = np.clip(ratio, 1.0 - eps_low, 1.0 + eps_high)

        surr1 = ratio * adv_vec
        surr2 = ratio_clipped * adv_vec
        pg_obj = np.minimum(surr1, surr2)

        is_clipped = surr2 < surr1
        clipped_count += int(np.sum(is_clipped))
        all_ratios.append(ratio)

        # Token-level policy gradient update with stop-gradient A_t
        total_loss += -float(np.sum(pg_obj)) * inv_tokens
        grad_pg = np.where(is_clipped, 0.0, -ratio * adv_vec) * inv_tokens

        if ref_logprobs_fn is not None:
            ref_logp = np.asarray(ref_logprobs_fn(traj), dtype=np.float64)
            if ref_logp.size == t_len:
                kl_vec, _ = schulman_k3_kl_and_grad(logp, ref_logp)
                all_kls.append(kl_vec)

        token_grads[traj.trajectory_id] = grad_pg

    concat_ratios = np.concatenate(all_ratios) if all_ratios else np.array([1.0])
    mean_ratio_std = float(np.std(concat_ratios))
    mean_teacher_kl = (
        float(np.mean(np.concatenate(all_teacher_kls))) if all_teacher_kls else 0.0
    )
    mean_kl = float(np.mean(np.concatenate(all_kls))) if all_kls else mean_teacher_kl
    clip_fraction = clipped_count / max(1, total_tokens)

    return RLVRStepOutput(
        algorithm="opd",
        loss=float(total_loss),
        token_grads=token_grads,
        advantages=adv_arrays,
        clip_fraction=float(clip_fraction),
        mean_kl=mean_kl,
        mean_ratio_std=mean_ratio_std,
        zero_var_group_ratio=float(zero_var_ratio),
        active_group_ratio=float(active_group_ratio),
        active_tokens=total_tokens,
        active_trajectories=len(trajectories),
        extra_metrics={
            "teacher_reverse_kl": mean_teacher_kl,
            "token_ratio_std": mean_ratio_std,
        },
    )

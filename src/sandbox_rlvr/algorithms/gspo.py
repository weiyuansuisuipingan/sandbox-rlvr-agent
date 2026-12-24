"""Qwen GSPO (Group Sequence Policy Optimization).

Implements Qwen's sequence-level importance sampling objective:
- Length-normalized geometric-mean sequence importance ratio:
      s_i(theta) = exp( (1 / |y_i|) * sum_t (logp_{i,t} - old_logp_{i,t}) )
- Sequence-level clipping [1 - gspo_clip_eps, 1 + gspo_clip_eps] with tight eps
  (e.g. 0.004) matching the lower variance of geometric-mean ratios.
- Sequence-level gradient scaling: dL/d(logp_{i,t}) = -(1 / N) * (s_i * A_i / T_i)
  uniformly across tokens of unclipped sequences, and 0 for clipped sequences.
- Diagnostic comparison between sequence-level ratio variance and token-level ratio variance.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from sandbox_rlvr.algorithms.dapo import compute_overlong_penalty
from sandbox_rlvr.algorithms.grpo import (
    LogProbsFn,
    RLVRStepOutput,
    compute_group_advantages,
    group_trajectories_by_task,
    schulman_k3_kl_and_grad,
)
from sandbox_rlvr.schemas import RLHyperParams, Trajectory


def compute_sequence_importance_ratio(
    logp: np.ndarray,
    old_logp: np.ndarray,
) -> float:
    """Compute length-normalized geometric-mean sequence importance ratio.

    s_i = (pi_theta(y_i | x) / pi_old(y_i | x))^(1 / |y_i|)
        = exp( mean_t(logp_t - old_logp_t) )
    """
    lp = np.asarray(logp, dtype=np.float64)
    olp = np.asarray(old_logp, dtype=np.float64)
    if lp.size == 0 or olp.size == 0:
        return 1.0
    mean_log_diff = float(np.mean(lp - olp))
    return float(np.exp(np.clip(mean_log_diff, -20.0, 20.0)))


def compute_ratio_variance_comparison(
    seq_ratios: np.ndarray,
    token_ratios: np.ndarray,
) -> dict[str, float]:
    """Compare variance/std of GSPO sequence ratios vs token-level ratios."""
    sr = np.asarray(seq_ratios, dtype=np.float64)
    tr = np.asarray(token_ratios, dtype=np.float64)
    seq_std = float(np.std(sr)) if sr.size > 0 else 0.0
    tok_std = float(np.std(tr)) if tr.size > 0 else 0.0
    seq_var = seq_std * seq_std
    tok_var = tok_std * tok_std
    reduction = tok_var / (seq_var + 1e-12) if tok_var > 0.0 else 1.0
    return {
        "seq_ratio_std": seq_std,
        "token_ratio_std": tok_std,
        "variance_reduction_ratio": float(reduction),
    }


def gspo_loss_and_grads(
    trajectories: Sequence[Trajectory],
    current_logprobs_fn: LogProbsFn,
    ref_logprobs_fn: LogProbsFn | None,
    hparams: RLHyperParams,
) -> RLVRStepOutput:
    """Compute exact Qwen GSPO loss and per-token dL/d(logp) gradients."""
    if not trajectories:
        return RLVRStepOutput(
            algorithm="gspo",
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
    active_trajs: list[Trajectory] = []
    traj_advantages: dict[str, float] = {}
    zero_var_groups = 0

    for _task_id, group in groups.items():
        rewards = []
        for t in group:
            r = float(t.reward.total_reward)
            if abs(t.reward.overlong_penalty) <= 1e-9:
                t_len = t.total_tokens if t.total_tokens > 0 else len(t.token_ids)
                r += 0.5 * compute_overlong_penalty(
                    t_len, hparams.overlong_threshold, hparams.overlong_max_len
                )
            rewards.append(r)
        advs, is_zero_var = compute_group_advantages(np.array(rewards, dtype=np.float64))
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

    n_groups = max(1, len(groups))
    zero_var_ratio = zero_var_groups / n_groups
    active_group_ratio = 1.0 - zero_var_ratio

    token_grads: dict[str, np.ndarray] = {}
    adv_arrays: dict[str, np.ndarray] = {}
    active_ids = {t.trajectory_id for t in active_trajs}

    for traj in trajectories:
        if traj.trajectory_id not in active_ids:
            t_len = len(traj.token_ids)
            token_grads[traj.trajectory_id] = np.zeros(t_len, dtype=np.float64)
            adv_arrays[traj.trajectory_id] = np.zeros(t_len, dtype=np.float64)

    if not active_trajs:
        return RLVRStepOutput(
            algorithm="gspo",
            loss=0.0,
            token_grads=token_grads,
            advantages=adv_arrays,
            clip_fraction=0.0,
            mean_kl=0.0,
            mean_ratio_std=0.0,
            zero_var_group_ratio=float(zero_var_ratio),
            active_group_ratio=float(active_group_ratio),
            active_tokens=0,
            active_trajectories=0,
        )

    n_active = len(active_trajs)
    eps = float(hparams.gspo_clip_eps)
    kl_beta = float(hparams.kl_beta)

    total_loss = 0.0
    seq_ratios: list[float] = []
    all_token_ratios: list[np.ndarray] = []
    all_kls: list[np.ndarray] = []
    clipped_sequences = 0
    total_active_tokens = 0

    for traj in active_trajs:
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

        total_active_tokens += t_len
        adv = traj_advantages[traj.trajectory_id]
        adv_arrays[traj.trajectory_id] = np.full(t_len, adv, dtype=np.float64)

        # Sequence-level geometric-mean importance ratio
        s_i = compute_sequence_importance_ratio(logp, old_logp)
        seq_ratios.append(s_i)
        # Also compute token ratios strictly for variance comparison diagnostics
        tok_ratio = np.exp(np.clip(logp - old_logp, -20.0, 20.0))
        all_token_ratios.append(tok_ratio)

        s_clipped = float(np.clip(s_i, 1.0 - eps, 1.0 + eps))
        surr1 = s_i * adv
        surr2 = s_clipped * adv
        is_clipped = surr2 < surr1
        if is_clipped:
            clipped_sequences += 1

        pg_loss_i = -min(surr1, surr2)

        # Exact derivative: ds_i / d(logp_{i,t}) = s_i / T_i
        if is_clipped:
            grad_pg = np.zeros(t_len, dtype=np.float64)
        else:
            grad_pg = np.full(t_len, -(s_i * adv) / (n_active * t_len), dtype=np.float64)

        kl_loss_i = 0.0
        grad_kl = np.zeros(t_len, dtype=np.float64)
        if ref_logprobs_fn is not None:
            ref_logp = np.asarray(ref_logprobs_fn(traj), dtype=np.float64)
            if ref_logp.size == t_len:
                kl_vec, dkl_dlogp = schulman_k3_kl_and_grad(logp, ref_logp)
                all_kls.append(kl_vec)
                if kl_beta > 0.0:
                    kl_loss_i = kl_beta * float(np.mean(kl_vec))
                    grad_kl = (kl_beta / (n_active * t_len)) * dkl_dlogp

        total_loss += (pg_loss_i + kl_loss_i) / n_active
        token_grads[traj.trajectory_id] = grad_pg + grad_kl

    seq_ratios_arr = np.array(seq_ratios, dtype=np.float64)
    tok_ratios_arr = np.concatenate(all_token_ratios) if all_token_ratios else np.array([1.0])
    var_cmp = compute_ratio_variance_comparison(seq_ratios_arr, tok_ratios_arr)
    mean_kl = float(np.mean(np.concatenate(all_kls))) if all_kls else 0.0
    clip_fraction = clipped_sequences / max(1, len(seq_ratios))

    return RLVRStepOutput(
        algorithm="gspo",
        loss=float(total_loss),
        token_grads=token_grads,
        advantages=adv_arrays,
        clip_fraction=float(clip_fraction),
        mean_kl=mean_kl,
        mean_ratio_std=var_cmp["seq_ratio_std"],
        zero_var_group_ratio=float(zero_var_ratio),
        active_group_ratio=float(active_group_ratio),
        active_tokens=total_active_tokens,
        active_trajectories=n_active,
        extra_metrics=var_cmp,
    )

"""Comprehensive mathematical QA tests for GRPO, DAPO, GSPO, and OPD."""

from __future__ import annotations

import numpy as np
import pytest

from sandbox_rlvr.algorithms import (
    compute_group_advantages,
    compute_opd_token_advantages,
    compute_overlong_penalty,
    compute_rlvr_step,
    compute_sequence_importance_ratio,
    dapo_loss_and_grads,
    dynamic_sample_filter,
    grpo_loss_and_grads,
    gspo_loss_and_grads,
    opd_loss_and_grads,
    schulman_k3_kl_and_grad,
)
from sandbox_rlvr.schemas import (
    RewardBreakdown,
    RLAlgorithmName,
    RLHyperParams,
    TaskDomain,
    Trajectory,
)


def _make_traj(
    tid: str,
    task_id: str,
    reward_val: float,
    old_logprobs: list[float],
    teacher_logprobs: list[float] | None = None,
    total_tokens: int | None = None,
    overlong_penalty: float = 0.0,
) -> Trajectory:
    n = len(old_logprobs)
    return Trajectory(
        trajectory_id=tid,
        task_id=task_id,
        domain=TaskDomain.CODING,
        reward=RewardBreakdown(
            total_reward=reward_val,
            outcome_reward=reward_val,
            format_reward=0.0,
            overlong_penalty=overlong_penalty,
            passed=reward_val > 0.5,
            pass_rate=1.0 if reward_val > 0.5 else 0.0,
        ),
        total_tokens=total_tokens if total_tokens is not None else n,
        token_ids=list(range(n)),
        old_logprobs=list(old_logprobs),
        teacher_logprobs=list(teacher_logprobs) if teacher_logprobs is not None else [0.0] * n,
    )


def test_grpo_advantages_zero_var_clipping_and_schulman_k3() -> None:
    """Verify GRPO group normalization, zero-var detection, token clipping, and Schulman k3 KL >= 0."""
    # Group advantage normalization
    advs, is_zv = compute_group_advantages(np.array([0.0, 1.0, 1.0, 0.0]))
    assert is_zv is False
    assert np.mean(advs) == pytest.approx(0.0, abs=1e-7)
    assert np.std(advs) == pytest.approx(1.0, abs=1e-6)
    assert advs[1] > 0.0 and advs[0] < 0.0

    # Zero-variance group detection
    zv_advs, is_zv2 = compute_group_advantages(np.array([0.5, 0.5, 0.5, 0.5]))
    assert is_zv2 is True
    assert np.allclose(zv_advs, 0.0)

    # Schulman k3 KL non-negativity + finite difference gradient check
    rng = np.random.default_rng(7)
    logp = rng.normal(-2.0, 1.0, size=64)
    ref_logp = rng.normal(-2.0, 1.0, size=64)
    kl, grad = schulman_k3_kl_and_grad(logp, ref_logp)
    assert np.all(kl >= -1e-12)
    kl_same, grad_same = schulman_k3_kl_and_grad(logp, logp)
    assert np.allclose(kl_same, 0.0, atol=1e-12)
    assert np.allclose(grad_same, 0.0, atol=1e-12)

    eps_fd = 1e-6
    kl_plus, _ = schulman_k3_kl_and_grad(logp + eps_fd, ref_logp)
    kl_minus, _ = schulman_k3_kl_and_grad(logp - eps_fd, ref_logp)
    fd_grad = (kl_plus - kl_minus) / (2 * eps_fd)
    assert np.allclose(grad, fd_grad, atol=1e-5)

    # Token-level clipping & zero-var retention in grpo_loss_and_grads
    t1 = _make_traj("t1", "task_active", 1.0, [-1.0, -1.0, -1.0, -1.0])
    t2 = _make_traj("t2", "task_active", 0.0, [-1.0, -1.0, -1.0, -1.0])
    t3 = _make_traj("t3", "task_zv", 0.0, [-1.0, -1.0])
    t4 = _make_traj("t4", "task_zv", 0.0, [-1.0, -1.0])

    # Push t1 token 0 ratio = exp(0.30) = 1.3498 > 1 + 0.20 (clipped), others inside bounds
    cur_map = {
        "t1": np.array([-0.70, -1.0, -1.0, -1.0]),
        "t2": np.array([-1.0, -1.0, -1.0, -1.0]),
        "t3": np.array([-1.0, -1.0]),
        "t4": np.array([-1.0, -1.0]),
    }
    ref_map = {k: np.full_like(v, -1.2) for k, v in cur_map.items()}
    hp = RLHyperParams(algorithm=RLAlgorithmName.GRPO, clip_eps_low=0.20, kl_beta=0.02)

    out = grpo_loss_and_grads([t1, t2, t3, t4], lambda tr: cur_map[tr.trajectory_id], lambda tr: ref_map[tr.trajectory_id], hp)
    assert out.zero_var_group_ratio == pytest.approx(0.5)
    assert out.active_group_ratio == pytest.approx(0.5)
    assert out.active_trajectories == 4  # Vanilla GRPO keeps zero-var trajectories
    assert out.clip_fraction > 0.0
    assert out.mean_kl > 0.0

    # With kl_beta=0, clipped token 0 of t1 has exact 0.0 gradient
    hp_no_kl = hp.model_copy(update={"kl_beta": 0.0})
    out_nokl = grpo_loss_and_grads([t1, t2, t3, t4], lambda tr: cur_map[tr.trajectory_id], None, hp_no_kl)
    assert out_nokl.token_grads["t1"][0] == pytest.approx(0.0)
    assert out_nokl.token_grads["t1"][1] < 0.0  # Positive advantage -> negative dL/dlogp
    assert np.allclose(out_nokl.token_grads["t3"], 0.0)


def test_dapo_dynamic_sampling_clip_higher_token_norm_and_overlong() -> None:
    """Verify DAPO dynamic sampling, asymmetric Clip-Higher, token-level norm, and overlong shaping."""
    # Overlong penalty curve in [-1.0, 0.0]
    assert compute_overlong_penalty(300, 320, 480) == 0.0
    assert compute_overlong_penalty(400, 320, 480) == pytest.approx(-0.5)
    assert compute_overlong_penalty(500, 320, 480) == pytest.approx(-1.0)

    # Dynamic sampling drops zero-variance group
    t_act1 = _make_traj("a1", "task_a", 1.0, [-1.0] * 4, total_tokens=100)
    t_act2 = _make_traj("a2", "task_a", 0.0, [-1.0] * 8, total_tokens=100)
    t_zv1 = _make_traj("z1", "task_z", 0.0, [-1.0] * 4, total_tokens=100)
    t_zv2 = _make_traj("z2", "task_z", 0.0, [-1.0] * 4, total_tokens=100)

    hp = RLHyperParams(
        algorithm=RLAlgorithmName.DAPO,
        clip_eps_low=0.20,
        clip_eps_high=0.28,
        dynamic_sampling=True,
    )
    active, advs, zv_ratio, act_ratio = dynamic_sample_filter([t_act1, t_act2, t_zv1, t_zv2], hp)
    assert [t.trajectory_id for t in active] == ["a1", "a2"]
    assert zv_ratio == pytest.approx(0.5)
    assert act_ratio == pytest.approx(0.5)
    assert advs["a1"] > 0.0 and advs["a2"] < 0.0

    # Clip-Higher asymmetric check: ratio = 1.24 is unclipped in DAPO [0.80, 1.28], clipped in GRPO [0.80, 1.20]
    log_shift_124 = float(np.log(1.24))
    cur_124 = {
        "a1": np.full(4, -1.0 + log_shift_124),
        "a2": np.full(8, -1.0),
        "z1": np.full(4, -1.0),
        "z2": np.full(4, -1.0),
    }
    dapo_124 = dapo_loss_and_grads([t_act1, t_act2, t_zv1, t_zv2], lambda tr: cur_124[tr.trajectory_id], None, hp)
    grpo_124 = grpo_loss_and_grads(
        [t_act1, t_act2],
        lambda tr: cur_124[tr.trajectory_id],
        None,
        hp.model_copy(update={"algorithm": RLAlgorithmName.GRPO, "kl_beta": 0.0}),
    )
    assert dapo_124.clip_fraction == pytest.approx(0.0)
    assert grpo_124.clip_fraction > 0.0
    assert dapo_124.active_trajectories == 2
    assert dapo_124.active_tokens == 12
    assert np.allclose(dapo_124.token_grads["z1"], 0.0)

    # Ratio = 1.35 > 1 + 0.28 MUST be clipped on the upper side in DAPO
    log_shift_135 = float(np.log(1.35))
    cur_135 = {**cur_124, "a1": np.full(4, -1.0 + log_shift_135)}
    dapo_135 = dapo_loss_and_grads([t_act1, t_act2], lambda tr: cur_135[tr.trajectory_id], None, hp)
    assert dapo_135.extra_metrics["clip_high_fraction"] > 0.0
    assert np.allclose(dapo_135.token_grads["a1"], 0.0)

    # Token-level normalization check: at ratio=1, per-token grad magnitude is equal across lengths (|adv|/sum_T)
    cur_eq = {"a1": np.full(4, -1.0), "a2": np.full(8, -1.0)}
    dapo_eq = dapo_loss_and_grads([t_act1, t_act2], lambda tr: cur_eq[tr.trajectory_id], None, hp)
    # Since |adv(a1)| == |adv(a2)| == 1.0, every token gets |grad| == 1/12 regardless of traj length (4 vs 8)
    assert np.allclose(np.abs(dapo_eq.token_grads["a1"]), 1.0 / 12.0, atol=1e-6)
    assert np.allclose(np.abs(dapo_eq.token_grads["a2"]), 1.0 / 12.0, atol=1e-6)


def test_gspo_sequence_ratio_clipping_and_lower_variance() -> None:
    """Verify GSPO geometric-mean sequence ratio, sequence-level clipping, and variance reduction vs GRPO."""
    logp = np.array([-1.0, -1.4, -0.6, -1.2])
    old_logp = np.array([-1.1, -1.2, -0.8, -1.1])
    expected_s = float(np.exp(np.mean(logp - old_logp)))
    assert compute_sequence_importance_ratio(logp, old_logp) == pytest.approx(expected_s, rel=1e-12)

    # Generate noisy token-level log-ratio perturbations across multiple long sequences
    rng = np.random.default_rng(123)
    trajs: list[Trajectory] = []
    cur_map: dict[str, np.ndarray] = {}
    for i in range(12):
        old_lp = rng.normal(-2.0, 0.3, size=48)
        # Zero-mean per-token drift noise causes large token-ratio std, but cancels under geometric mean
        noise = rng.normal(0.0, 0.25, size=48)
        cur_lp = old_lp + noise
        tid = f"g{i}"
        trajs.append(_make_traj(tid, f"task_{i // 4}", float(i % 2), old_lp.tolist(), total_tokens=160))
        cur_map[tid] = cur_lp

    hp = RLHyperParams(algorithm=RLAlgorithmName.GSPO, gspo_clip_eps=0.05, kl_beta=0.0, dynamic_sampling=True)
    gspo_out = gspo_loss_and_grads(trajs, lambda tr: cur_map[tr.trajectory_id], None, hp)
    grpo_out = grpo_loss_and_grads(
        trajs,
        lambda tr: cur_map[tr.trajectory_id],
        None,
        hp.model_copy(update={"algorithm": RLAlgorithmName.GRPO, "kl_beta": 0.0}),
    )

    assert gspo_out.mean_ratio_std < grpo_out.mean_ratio_std
    assert gspo_out.extra_metrics["variance_reduction_ratio"] > 5.0

    # Sequence-level clipping check: tight gspo_clip_eps=0.004 clips a sequence with mean log-diff +0.02
    t_pos = _make_traj("p1", "task_c", 1.0, [-1.0] * 10, total_tokens=100)
    t_neg = _make_traj("p2", "task_c", 0.0, [-1.0] * 10, total_tokens=100)
    cur_clip = {
        "p1": np.full(10, -0.98),  # s_1 = exp(0.02) ~ 1.0202 > 1.004 -> clipped!
        "p2": np.full(10, -1.00),  # s_2 = 1.0 -> unclipped
    }
    hp_tight = RLHyperParams(algorithm=RLAlgorithmName.GSPO, gspo_clip_eps=0.004, kl_beta=0.0)
    out_clip = gspo_loss_and_grads([t_pos, t_neg], lambda tr: cur_clip[tr.trajectory_id], None, hp_tight)
    assert out_clip.clip_fraction == pytest.approx(0.5)
    assert np.allclose(out_clip.token_grads["p1"], 0.0)
    # Unclipped sequence distributes gradient uniformly across all tokens
    assert np.allclose(out_clip.token_grads["p2"], out_clip.token_grads["p2"][0])
    assert out_clip.token_grads["p2"][0] > 0.0  # negative advantage -> positive dL/dlogp


def test_opd_reverse_kl_and_nonzero_grad_on_zero_variance_group() -> None:
    """Verify OPD exact negative reverse KL and informative non-zero gradients when outcome variance is 0."""
    student_lp = np.array([-2.0, -1.5, -3.0, -0.8])
    teacher_lp = np.array([-0.5, -1.5, -1.0, -2.0])

    # Pure reverse KL (outcome_weight=0.0)
    pure_adv = compute_opd_token_advantages(student_lp, teacher_lp, outcome_advantage=0.0, outcome_weight=0.0)
    assert np.allclose(pure_adv, teacher_lp - student_lp)

    # Blended reverse KL + outcome advantage
    w = 0.35
    blended_adv = compute_opd_token_advantages(student_lp, teacher_lp, outcome_advantage=1.2, outcome_weight=w)
    assert np.allclose(blended_adv, (1.0 - w) * (teacher_lp - student_lp) + w * 1.2)

    # Zero outcome variance group (all trajectories fail with identical reward 0.0)
    trajs = [
        _make_traj(
            f"zv_{i}",
            "hard_task",
            reward_val=0.0,
            old_logprobs=student_lp.tolist(),
            teacher_logprobs=teacher_lp.tolist(),
            total_tokens=120,
        )
        for i in range(4)
    ]
    hp = RLHyperParams(algorithm=RLAlgorithmName.OPD, opd_outcome_weight=0.35)

    opd_out = opd_loss_and_grads(trajs, lambda tr: student_lp, None, hp)
    grpo_out = grpo_loss_and_grads(
        trajs,
        lambda tr: student_lp,
        None,
        hp.model_copy(update={"algorithm": RLAlgorithmName.GRPO, "kl_beta": 0.0}),
    )

    # GRPO collapses to zero gradients, whereas OPD keeps 100% active groups and non-zero grads
    assert all(np.allclose(g, 0.0) for g in grpo_out.token_grads.values())
    assert opd_out.zero_var_group_ratio == pytest.approx(1.0)
    assert opd_out.active_group_ratio == pytest.approx(1.0)
    assert opd_out.active_trajectories == 4
    for tid, g in opd_out.token_grads.items():
        assert np.linalg.norm(g) > 0.0
        # Where teacher_lp > student_lp (idx 0, 2), dL/dlogp < 0 to increase student probability
        assert g[0] < 0.0
        assert g[2] < 0.0
        # Where teacher_lp < student_lp (idx 3), dL/dlogp > 0 to decrease student probability
        assert g[3] > 0.0

    # Unified compute_rlvr_step dispatches cleanly across all 4 algorithms
    for algo in ("grpo", "dapo", "gspo", "opd"):
        step_out = compute_rlvr_step(algo, trajs, lambda tr: student_lp, None, hp)
        assert step_out.algorithm == algo

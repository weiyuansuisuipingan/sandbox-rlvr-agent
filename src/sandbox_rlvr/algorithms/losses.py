"""Unified RLVR loss and gradient dispatcher across GRPO, DAPO, GSPO, and OPD."""

from __future__ import annotations

from typing import Sequence

from sandbox_rlvr.algorithms.dapo import dapo_loss_and_grads
from sandbox_rlvr.algorithms.grpo import LogProbsFn, RLVRStepOutput, grpo_loss_and_grads
from sandbox_rlvr.algorithms.gspo import gspo_loss_and_grads
from sandbox_rlvr.algorithms.opd import opd_loss_and_grads
from sandbox_rlvr.schemas import RLAlgorithmName, RLHyperParams, Trajectory


def compute_rlvr_step(
    algorithm: RLAlgorithmName | str,
    trajectories: Sequence[Trajectory],
    current_logprobs_fn: LogProbsFn,
    ref_logprobs_fn: LogProbsFn | None,
    hparams: RLHyperParams,
) -> RLVRStepOutput:
    """Dispatch an RLVR optimization step to GRPO, DAPO, GSPO, or OPD."""
    algo = algorithm if isinstance(algorithm, RLAlgorithmName) else RLAlgorithmName(str(algorithm).lower())

    if algo == RLAlgorithmName.GRPO:
        return grpo_loss_and_grads(
            trajectories=trajectories,
            current_logprobs_fn=current_logprobs_fn,
            ref_logprobs_fn=ref_logprobs_fn,
            hparams=hparams,
        )
    if algo == RLAlgorithmName.DAPO:
        return dapo_loss_and_grads(
            trajectories=trajectories,
            current_logprobs_fn=current_logprobs_fn,
            ref_logprobs_fn=ref_logprobs_fn,
            hparams=hparams,
        )
    if algo == RLAlgorithmName.GSPO:
        return gspo_loss_and_grads(
            trajectories=trajectories,
            current_logprobs_fn=current_logprobs_fn,
            ref_logprobs_fn=ref_logprobs_fn,
            hparams=hparams,
        )
    if algo == RLAlgorithmName.OPD:
        return opd_loss_and_grads(
            trajectories=trajectories,
            current_logprobs_fn=current_logprobs_fn,
            ref_logprobs_fn=ref_logprobs_fn,
            hparams=hparams,
        )
    raise ValueError(f"Unsupported RLVR algorithm: {algorithm!r}")

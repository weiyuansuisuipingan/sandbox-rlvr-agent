"""Executable Coding & SQL RLVR benchmark registry, verifiers, and Step-level MDP environments."""

from sandbox_rlvr.envs.coding_env import CodingSandboxEnv
from sandbox_rlvr.envs.registry import TaskRegistry, build_default_registry
from sandbox_rlvr.envs.sql_env import SQLSandboxEnv
from sandbox_rlvr.envs.verifiers import (
    CodeVerifier,
    SQLVerifier,
    compute_overlong_shaping,
    compute_rlvr_reward,
)

__all__ = [
    "TaskRegistry",
    "CodingSandboxEnv",
    "SQLSandboxEnv",
    "CodeVerifier",
    "SQLVerifier",
    "compute_rlvr_reward",
    "compute_overlong_shaping",
    "build_default_registry",
]

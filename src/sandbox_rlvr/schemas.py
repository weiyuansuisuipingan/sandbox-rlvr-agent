"""Shared Pydantic data models and contracts across sandbox, envs, RLVR algorithms, and API."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class TaskDomain(str, Enum):
    CODING = "coding"
    SQL = "sql"


class ActionType(str, Enum):
    INSPECT = "inspect"
    EDIT_FILE = "edit_file"
    RUN_PYTHON = "run_python"
    RUN_SQL = "run_sql"
    RUN_TESTS = "run_tests"
    HTTP_EGRESS = "http_egress"
    SUBMIT = "submit"


class NetworkRule(BaseModel):
    host: str
    allowed: bool = True
    methods: list[str] = Field(default_factory=lambda: ["GET", "POST"])


class NetworkPolicy(BaseModel):
    default_action: Literal["deny", "allow"] = "deny"
    rules: list[NetworkRule] = Field(default_factory=list)


class CredentialBinding(BaseModel):
    name: str
    env_var: str
    target_hosts: list[str]
    header_name: str = "Authorization"
    header_prefix: str = "Bearer "
    placeholder: str = "osb_placeholder_redacted"


class SandboxConfig(BaseModel):
    backend: Literal["local", "opensandbox", "docker"] = "local"
    timeout_seconds: float = 5.0
    max_output_chars: int = 8000
    memory_limit_mb: int = 256
    network_policy: NetworkPolicy = Field(default_factory=NetworkPolicy)
    opensandbox_domain: str | None = None
    opensandbox_api_key: str | None = None


class SandboxExecResult(BaseModel):
    sandbox_id: str
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    duration_ms: float = 0.0
    egress_audit: list[dict[str, Any]] = Field(default_factory=list)


class EgressResponse(BaseModel):
    allowed: bool
    status_code: int
    host: str
    injected_credential: str | None = None
    body: str = ""
    blocked_reason: str | None = None


class TaskSpec(BaseModel):
    task_id: str
    domain: TaskDomain
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    title: str
    prompt: str
    # Coding fields
    starter_files: dict[str, str] = Field(default_factory=dict)
    public_tests: str = ""
    hidden_tests: str = ""
    target_file: str = "solution.py"
    reference_solution: str = ""
    # SQL fields
    schema_sql: str = ""
    seed_sql: str = ""
    expected_columns: list[str] = Field(default_factory=list)
    expected_rows: list[list[Any]] = Field(default_factory=list)
    order_sensitive: bool = True
    reference_sql: str = ""
    # Candidate pool for deterministic local simulation & policy learning
    candidate_strategies: list[dict[str, Any]] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class AgentAction(BaseModel):
    action_type: ActionType
    thought: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    raw_text: str = ""


class TurnRecord(BaseModel):
    step_idx: int
    action: AgentAction
    observation: str
    format_valid: bool = True
    step_reward: float = 0.0
    duration_ms: float = 0.0
    token_ids: list[int] = Field(default_factory=list)
    old_logprobs: list[float] = Field(default_factory=list)
    teacher_logprobs: list[float] = Field(default_factory=list)


class RewardBreakdown(BaseModel):
    total_reward: float
    outcome_reward: float
    format_reward: float
    step_bonus: float = 0.0
    efficiency_penalty: float = 0.0
    overlong_penalty: float = 0.0
    security_penalty: float = 0.0
    passed: bool = False
    pass_rate: float = 0.0
    verifier_details: str = ""


class Trajectory(BaseModel):
    trajectory_id: str
    task_id: str
    domain: TaskDomain
    policy_version: int = 0
    turns: list[TurnRecord] = Field(default_factory=list)
    reward: RewardBreakdown
    total_tokens: int = 0
    token_ids: list[int] = Field(default_factory=list)
    old_logprobs: list[float] = Field(default_factory=list)
    teacher_logprobs: list[float] = Field(default_factory=list)
    strategy_idx: int = 0
    stale_steps: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RLAlgorithmName(str, Enum):
    GRPO = "grpo"
    DAPO = "dapo"
    GSPO = "gspo"
    OPD = "opd"


class RLHyperParams(BaseModel):
    algorithm: RLAlgorithmName = RLAlgorithmName.GSPO
    group_size: int = 4
    learning_rate: float = 0.15
    clip_eps_low: float = 0.2
    clip_eps_high: float = 0.28
    gspo_clip_eps: float = 0.004
    kl_beta: float = 0.02
    opd_outcome_weight: float = 0.35
    dynamic_sampling: bool = True
    max_staleness: int = 2
    overlong_threshold: int = 320
    overlong_max_len: int = 480


class RLStepMetrics(BaseModel):
    step: int
    algorithm: str
    loss: float
    mean_reward: float
    pass_rate: float
    coding_pass_rate: float = 0.0
    sql_pass_rate: float = 0.0
    zero_var_group_ratio: float = 0.0
    active_group_ratio: float = 1.0
    mean_kl: float = 0.0
    clip_fraction: float = 0.0
    mean_ratio_std: float = 0.0
    dropped_stale_trajectories: int = 0
    mean_turns: float = 0.0
    avg_sandbox_ms: float = 0.0

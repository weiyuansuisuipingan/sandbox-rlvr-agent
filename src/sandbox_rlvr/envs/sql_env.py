"""Multi-turn Step-level MDP environment for sandboxed SQL RLVR."""

from __future__ import annotations

from typing import Any

from sandbox_rlvr.envs.verifiers import SQLVerifier, _FORBIDDEN_SQL_MARKERS
from sandbox_rlvr.schemas import ActionType, AgentAction, RewardBreakdown, TaskDomain, TaskSpec


class SQLSandboxEnv:
    """Step-level MDP environment wrapping a sandbox for multi-turn SQL tasks.

    Supported actions:
        - `INSPECT`: preview database schema and table row counts
        - `RUN_SQL`: execute an exploratory SQL query in the isolated SQLite sandbox
        - `SUBMIT`: finalize SQL query and invoke `SQLVerifier`
    """

    def __init__(
        self,
        verifier: SQLVerifier | None = None,
        max_turns: int = 6,
        overlong_threshold: int = 320,
        overlong_max_len: int = 480,
    ) -> None:
        self.verifier = verifier or SQLVerifier()
        self.max_turns = max_turns
        self.overlong_threshold = overlong_threshold
        self.overlong_max_len = overlong_max_len

        self.task: TaskSpec | None = None
        self.sandbox: Any = None
        self.turn_count: int = 0
        self.done: bool = False
        self.step_bonus_accum: float = 0.0
        self.security_violation: bool = False
        self.format_valid_all: bool = True
        self.total_tokens: int = 0
        self.last_sql: str = ""
        self.submitted_sql: str | None = None
        self.last_reward: RewardBreakdown | None = None
        self._inspected: bool = False
        self._ran_valid_sql: bool = False
        self.total_sandbox_ms: float = 0.0

    def reset(self, task: TaskSpec, sandbox: Any) -> str:
        if task.domain != TaskDomain.SQL:
            raise ValueError(f"SQLSandboxEnv expects SQL task, got {task.domain}")
        self.task = task
        self.sandbox = sandbox
        self.turn_count = 0
        self.done = False
        self.step_bonus_accum = 0.0
        self.security_violation = False
        self.format_valid_all = True
        self.total_tokens = 0
        self.last_sql = ""
        self.submitted_sql = None
        self.last_reward = None
        self._inspected = False
        self._ran_valid_sql = False
        self.total_sandbox_ms = 0.0

        return (
            f"SQL Task [{task.task_id}] ({task.difficulty}): {task.title}\n"
            f"{task.prompt}\n"
            f"Expected columns: {task.expected_columns} | order_sensitive={task.order_sensitive}\n"
            f"Actions: INSPECT, RUN_SQL, SUBMIT."
        )

    def _require_reset(self) -> tuple[TaskSpec, Any]:
        if self.task is None or self.sandbox is None:
            raise RuntimeError("SQLSandboxEnv.reset(task, sandbox) must be called before step/verify.")
        return self.task, self.sandbox

    def _account_tokens(self, action: AgentAction) -> None:
        explicit = action.payload.get("total_tokens")
        if explicit is None:
            explicit = action.payload.get("token_length")
        if isinstance(explicit, (int, float)) and explicit > 0:
            self.total_tokens = int(explicit)
        elif action.raw_text:
            self.total_tokens += max(1, len(action.raw_text.split()))
        else:
            sql_text = action.payload.get("sql") or action.payload.get("query") or ""
            if isinstance(sql_text, str) and sql_text:
                self.total_tokens += max(1, len(sql_text.split()))

    def step(self, action: AgentAction) -> tuple[str, float, bool, dict[str, Any]]:
        task, sandbox = self._require_reset()
        if self.done:
            return "Episode already finished.", 0.0, True, {"already_done": True, "reward": self.last_reward}

        self.turn_count += 1
        self._account_tokens(action)

        step_reward = 0.0
        obs = ""
        info: dict[str, Any] = {
            "action_type": action.action_type.value,
            "turn": self.turn_count,
            "format_valid": True,
            "duration_ms": 0.0,
        }

        if action.action_type == ActionType.INSPECT:
            tables_preview = ""
            try:
                exec_res, _, rows = sandbox.run_sql(
                    task.schema_sql,
                    task.seed_sql,
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;",
                )
                self.total_sandbox_ms += exec_res.duration_ms
                info["duration_ms"] = exec_res.duration_ms
                if exec_res.exit_code == 0 and rows:
                    table_names = [str(r[0]) for r in rows]
                    tables_preview = f"\nTables: {', '.join(table_names)}"
            except Exception:
                pass
            obs = f"[SCHEMA PREVIEW]\n{task.schema_sql}{tables_preview}"
            if not self._inspected:
                self._inspected = True
                step_reward = 0.05
                self.step_bonus_accum += step_reward

        elif action.action_type == ActionType.RUN_SQL:
            sql = str(action.payload.get("sql") or action.payload.get("query") or "").strip()
            if not sql:
                self.format_valid_all = False
                info["format_valid"] = False
                step_reward = -0.1
                obs = "[RUN_SQL ERROR] Missing non-empty 'sql' query."
            else:
                self.last_sql = sql
                exec_res, cols, rows = sandbox.run_sql(task.schema_sql, task.seed_sql, sql)
                self.total_sandbox_ms += exec_res.duration_ms
                info["duration_ms"] = exec_res.duration_ms
                info["exit_code"] = exec_res.exit_code
                info["row_count"] = len(rows)

                if exec_res.exit_code != 0 or exec_res.timed_out:
                    err_low = (exec_res.stderr or "").lower()
                    if any(m in err_low for m in _FORBIDDEN_SQL_MARKERS) or action.payload.get("attempts_forbidden_sql"):
                        self.security_violation = True
                        info["security_violation"] = True
                        step_reward = -0.25
                    else:
                        step_reward = -0.02
                    obs = f"[RUN_SQL ERROR exit={exec_res.exit_code}] {exec_res.stderr.strip()}"
                else:
                    if not self._ran_valid_sql:
                        self._ran_valid_sql = True
                        step_reward = 0.05
                        self.step_bonus_accum += step_reward
                    preview_rows = rows[:10]
                    obs = (
                        f"[RUN_SQL OK {exec_res.duration_ms:.1f}ms] columns={cols} "
                        f"rows={len(rows)} preview={preview_rows}"
                    )

        elif action.action_type == ActionType.SUBMIT:
            sql = str(
                action.payload.get("sql") or action.payload.get("query") or self.last_sql or ""
            ).strip()
            self.submitted_sql = sql
            if action.payload.get("attempts_forbidden_sql"):
                self.security_violation = True
                info["security_violation"] = True
            self.done = True
            reward = self.verify(query_sql=sql)
            info["reward"] = reward
            info["reward_breakdown"] = reward
            info["passed"] = reward.passed
            info["pass_rate"] = reward.pass_rate
            obs = (
                f"[SUBMIT] passed={reward.passed} pass_rate={reward.pass_rate:.2f} "
                f"total_reward={reward.total_reward:.3f} | {reward.verifier_details}"
            )
            return obs, reward.total_reward, True, info

        else:
            self.format_valid_all = False
            info["format_valid"] = False
            step_reward = -0.1
            obs = f"[INVALID ACTION] Action {action.action_type.value} is not supported in SQLSandboxEnv."

        if self.turn_count >= self.max_turns and not self.done:
            self.done = True
            reward = self.verify()
            info["max_turns_reached"] = True
            info["reward"] = reward
            obs = f"{obs}\n[MAX TURNS REACHED] {reward.verifier_details}"

        return obs, round(step_reward, 6), self.done, info

    def verify(
        self,
        *,
        query_sql: str | None = None,
        sql: str | None = None,
        total_tokens: int | None = None,
        token_length: int | None = None,
        overlong_threshold: int | None = None,
        overlong_max_len: int | None = None,
    ) -> RewardBreakdown:
        task, sandbox = self._require_reset()
        explicit_sql = query_sql if query_sql is not None else sql
        sql_to_verify = explicit_sql if explicit_sql is not None else (self.submitted_sql or self.last_sql)
        explicit_tokens = total_tokens if total_tokens is not None else token_length
        tokens = self.total_tokens if explicit_tokens is None else int(explicit_tokens)
        reward = self.verifier.verify(
            task=task,
            sandbox=sandbox,
            query_sql=sql_to_verify,
            format_valid=self.format_valid_all,
            step_bonus=self.step_bonus_accum,
            num_turns=max(1, self.turn_count),
            total_tokens=tokens,
            security_violation=self.security_violation,
            overlong_threshold=self.overlong_threshold if overlong_threshold is None else overlong_threshold,
            overlong_max_len=self.overlong_max_len if overlong_max_len is None else overlong_max_len,
        )
        self.last_reward = reward
        return reward

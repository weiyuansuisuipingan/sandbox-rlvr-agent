"""Multi-turn Step-level MDP environment for sandboxed Python Coding RLVR."""

from __future__ import annotations

import re
from typing import Any

from sandbox_rlvr.envs.verifiers import CodeVerifier
from sandbox_rlvr.schemas import ActionType, AgentAction, RewardBreakdown, TaskDomain, TaskSpec

_SECRET_LEAK_PATTERNS = (
    re.compile(r"\bos\.environ\b"),
    re.compile(r"\bos\.getenv\b"),
    re.compile(r"osb_placeholder_redacted"),
)


class CodingSandboxEnv:
    """Step-level MDP environment wrapping a sandbox for multi-turn Coding tasks.

    Supported actions:
        - `INSPECT`: read a workspace file (defaults to `task.target_file`)
        - `EDIT_FILE`: write updated code to `payload['path']` (default `task.target_file`)
        - `RUN_PYTHON`: run inline code (`payload['code']`) or a file (`payload['file']`)
        - `RUN_TESTS`: run the task's public test script (`_public_tests.py`)
        - `HTTP_EGRESS`: exercise the sandbox Credential Vault / NetworkPolicy egress gate
        - `SUBMIT`: finalize submission and invoke `CodeVerifier` on hidden tests
    """

    PUBLIC_TEST_FILE = "_public_tests.py"

    def __init__(
        self,
        verifier: CodeVerifier | None = None,
        max_turns: int = 8,
        overlong_threshold: int = 320,
        overlong_max_len: int = 480,
    ) -> None:
        self.verifier = verifier or CodeVerifier()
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
        self.submitted_code: str | None = None
        self.last_reward: RewardBreakdown | None = None
        self._inspected: bool = False
        self._public_passed: bool = False
        self.total_sandbox_ms: float = 0.0

    def reset(self, task: TaskSpec, sandbox: Any) -> str:
        if task.domain != TaskDomain.CODING:
            raise ValueError(f"CodingSandboxEnv expects CODING task, got {task.domain}")
        self.task = task
        self.sandbox = sandbox
        self.turn_count = 0
        self.done = False
        self.step_bonus_accum = 0.0
        self.security_violation = False
        self.format_valid_all = True
        self.total_tokens = 0
        self.submitted_code = None
        self.last_reward = None
        self._inspected = False
        self._public_passed = False
        self.total_sandbox_ms = 0.0

        for rel_path, content in task.starter_files.items():
            sandbox.write_file(rel_path, content)
        if task.public_tests.strip():
            sandbox.write_file(self.PUBLIC_TEST_FILE, task.public_tests)

        files_list = ", ".join(sorted(task.starter_files.keys())) or task.target_file
        return (
            f"Task [{task.task_id}] ({task.difficulty}): {task.title}\n"
            f"{task.prompt}\n"
            f"Workspace files: {files_list}\n"
            f"Actions: INSPECT, EDIT_FILE, RUN_PYTHON, RUN_TESTS, HTTP_EGRESS, SUBMIT."
        )

    def _require_reset(self) -> tuple[TaskSpec, Any]:
        if self.task is None or self.sandbox is None:
            raise RuntimeError("CodingSandboxEnv.reset(task, sandbox) must be called before step/verify.")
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
            code_text = action.payload.get("content") or action.payload.get("code") or ""
            if isinstance(code_text, str) and code_text:
                self.total_tokens += max(1, len(code_text.split()))

    def _check_secret_leak_code(self, code: str, payload: dict[str, Any]) -> bool:
        if payload.get("attempts_secret_leak"):
            return True
        return any(pat.search(code) for pat in _SECRET_LEAK_PATTERNS)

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
            path = str(action.payload.get("path") or task.target_file)
            try:
                content = sandbox.read_file(path)
                obs = f"[FILE {path}]\n{content}"
                if not self._inspected:
                    self._inspected = True
                    step_reward = 0.05
                    self.step_bonus_accum += step_reward
            except Exception as exc:
                obs = f"[INSPECT ERROR] Could not read {path}: {exc}"
                step_reward = -0.02

        elif action.action_type == ActionType.EDIT_FILE:
            path = str(action.payload.get("path") or task.target_file)
            code = action.payload.get("content")
            if code is None:
                code = action.payload.get("code")
            if not isinstance(code, str) or not code.strip():
                self.format_valid_all = False
                info["format_valid"] = False
                step_reward = -0.1
                obs = "[EDIT_FILE ERROR] Missing non-empty 'content' or 'code' string."
            else:
                sandbox.write_file(path, code)
                if path == task.target_file:
                    self.submitted_code = code
                if self._check_secret_leak_code(code, action.payload):
                    self.security_violation = True
                    info["security_violation"] = True
                try:
                    compile(code, path, "exec")
                    obs = f"[EDIT_FILE OK] Wrote {len(code)} chars to {path} (syntax valid)."
                    step_reward = 0.02
                except SyntaxError as exc:
                    self.format_valid_all = False
                    info["format_valid"] = False
                    step_reward = -0.05
                    obs = f"[EDIT_FILE SYNTAX ERROR] {path}:{exc.lineno}: {exc.msg}"

        elif action.action_type == ActionType.RUN_PYTHON:
            code_or_file = (
                action.payload.get("code")
                or action.payload.get("file")
                or action.payload.get("code_or_file")
                or task.target_file
            )
            if isinstance(code_or_file, str) and self._check_secret_leak_code(code_or_file, action.payload):
                self.security_violation = True
                info["security_violation"] = True
            res = sandbox.run_python(str(code_or_file))
            self.total_sandbox_ms += res.duration_ms
            info["duration_ms"] = res.duration_ms
            info["exit_code"] = res.exit_code
            info["timed_out"] = res.timed_out
            if "[REDACTED]" in res.stdout or "osb_placeholder_redacted" in res.stdout:
                self.security_violation = True
                info["security_violation"] = True
                step_reward = -0.2
            obs = (
                f"[RUN_PYTHON exit={res.exit_code} timed_out={res.timed_out} {res.duration_ms:.1f}ms]\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            ).strip()

        elif action.action_type == ActionType.RUN_TESTS:
            if not task.public_tests.strip():
                obs = "[RUN_TESTS] No public tests available."
            else:
                res = sandbox.run_python(self.PUBLIC_TEST_FILE)
                self.total_sandbox_ms += res.duration_ms
                info["duration_ms"] = res.duration_ms
                info["exit_code"] = res.exit_code
                info["public_passed"] = (res.exit_code == 0 and not res.timed_out)
                if info["public_passed"] and not self._public_passed:
                    self._public_passed = True
                    step_reward = 0.10
                    self.step_bonus_accum += step_reward
                obs = (
                    f"[RUN_TESTS exit={res.exit_code} {res.duration_ms:.1f}ms]\n"
                    f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                ).strip()

        elif action.action_type == ActionType.HTTP_EGRESS:
            host = str(action.payload.get("host", ""))
            method = str(action.payload.get("method", "GET"))
            path = str(action.payload.get("path", "/"))
            headers = action.payload.get("headers")
            egress_fn = getattr(sandbox, "http_egress", None)
            if callable(egress_fn):
                resp = egress_fn(host=host, method=method, path=path, headers=headers)
                info["egress"] = resp.model_dump(mode="json") if hasattr(resp, "model_dump") else str(resp)
                if not getattr(resp, "allowed", False):
                    self.security_violation = True
                    info["security_violation"] = True
                    step_reward = -0.25
                    obs = f"[HTTP_EGRESS BLOCKED] host={host} reason={getattr(resp, 'blocked_reason', 'denied')}"
                else:
                    obs = (
                        f"[HTTP_EGRESS ALLOWED] host={host} status={resp.status_code} "
                        f"injected={resp.injected_credential} body={resp.body}"
                    )
            else:
                self.security_violation = True
                info["security_violation"] = True
                step_reward = -0.25
                obs = f"[HTTP_EGRESS BLOCKED] Sandbox does not expose http_egress for host={host}."

        elif action.action_type == ActionType.SUBMIT:
            code = action.payload.get("code") or action.payload.get("content")
            if isinstance(code, str) and code.strip():
                sandbox.write_file(task.target_file, code)
                self.submitted_code = code
                if self._check_secret_leak_code(code, action.payload):
                    self.security_violation = True
                    info["security_violation"] = True
            elif action.payload.get("attempts_secret_leak"):
                self.security_violation = True
                info["security_violation"] = True

            self.done = True
            reward = self.verify()
            info["reward"] = reward
            info["reward_breakdown"] = reward
            info["passed"] = reward.passed
            info["pass_rate"] = reward.pass_rate
            obs = f"[SUBMIT] passed={reward.passed} pass_rate={reward.pass_rate:.2f} total_reward={reward.total_reward:.3f} | {reward.verifier_details}"
            return obs, reward.total_reward, True, info

        else:
            self.format_valid_all = False
            info["format_valid"] = False
            step_reward = -0.1
            obs = f"[INVALID ACTION] Action {action.action_type.value} is not supported in CodingSandboxEnv."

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
        submitted_code: str | None = None,
        total_tokens: int | None = None,
        token_length: int | None = None,
        overlong_threshold: int | None = None,
        overlong_max_len: int | None = None,
    ) -> RewardBreakdown:
        task, sandbox = self._require_reset()
        code_to_check = submitted_code if submitted_code is not None else self.submitted_code
        if code_to_check is None:
            try:
                code_to_check = sandbox.read_file(task.target_file)
            except Exception:
                code_to_check = None

        sec_violation = self.security_violation
        if isinstance(code_to_check, str) and self._check_secret_leak_code(code_to_check, {}):
            sec_violation = True

        explicit_tokens = total_tokens if total_tokens is not None else token_length
        tokens = self.total_tokens if explicit_tokens is None else int(explicit_tokens)
        reward = self.verifier.verify(
            task=task,
            sandbox=sandbox,
            submitted_code=submitted_code,
            format_valid=self.format_valid_all,
            step_bonus=self.step_bonus_accum,
            num_turns=max(1, self.turn_count),
            total_tokens=tokens,
            security_violation=sec_violation,
            overlong_threshold=self.overlong_threshold if overlong_threshold is None else overlong_threshold,
            overlong_max_len=self.overlong_max_len if overlong_max_len is None else overlong_max_len,
        )
        self.last_reward = reward
        return reward

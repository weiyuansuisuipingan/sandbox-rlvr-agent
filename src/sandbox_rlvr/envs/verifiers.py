"""Executable RLVR verifiers for Coding & SQL sandboxes and reward shaping."""

from __future__ import annotations

import json
import math
from typing import Any

from sandbox_rlvr.schemas import RewardBreakdown, TaskSpec

_FORBIDDEN_SQL_MARKERS = (
    "forbidden",
    "blocked",
    "disallowed",
    "dangerous",
    "attach",
    "detach",
    "writable_schema",
    "load_extension",
)


def compute_overlong_shaping(
    total_tokens: int,
    overlong_threshold: int = 320,
    overlong_max_len: int = 480,
    max_penalty: float = 0.35,
) -> float:
    """DAPO soft overlong reward shaping.

    Returns a non-positive penalty in `[-max_penalty, 0.0]`:
    - `0.0` when `total_tokens <= overlong_threshold`
    - Linearly decays to `-max_penalty` as `total_tokens` approaches `overlong_max_len`
    """
    if total_tokens <= overlong_threshold:
        return 0.0
    span = max(1, overlong_max_len - overlong_threshold)
    ratio = min(1.0, (total_tokens - overlong_threshold) / span)
    return -round(abs(max_penalty) * ratio, 6)


def compute_rlvr_reward(
    pass_rate: float,
    passed: bool,
    format_valid: bool = True,
    step_bonus: float = 0.0,
    num_turns: int = 1,
    total_tokens: int = 0,
    security_violation: bool = False,
    verifier_details: str = "",
    *,
    overlong_threshold: int = 320,
    overlong_max_len: int = 480,
    max_overlong_penalty: float = 0.35,
    efficiency_turn_budget: int = 4,
    efficiency_penalty_per_turn: float = 0.05,
    security_penalty_amount: float = 0.5,
) -> RewardBreakdown:
    """Compute structured RLVR reward with outcome, format, step, efficiency, DAPO overlong, and security terms.

    All penalty fields (`efficiency_penalty`, `overlong_penalty`, `security_penalty`) are
    non-positive (`<= 0.0`) so that:
        `total_reward == outcome_reward + format_reward + step_bonus
                         + efficiency_penalty + overlong_penalty + security_penalty`
    """
    clamped_rate = max(0.0, min(1.0, float(pass_rate)))
    outcome_reward = 1.0 if passed else round(0.6 * clamped_rate, 6)
    format_reward = 0.1 if format_valid else -0.2
    clamped_step_bonus = round(max(-0.25, min(0.25, float(step_bonus))), 6)

    extra_turns = max(0, int(num_turns) - int(efficiency_turn_budget))
    efficiency_penalty = -round(extra_turns * float(efficiency_penalty_per_turn), 6)

    overlong_penalty = compute_overlong_shaping(
        total_tokens=int(total_tokens),
        overlong_threshold=overlong_threshold,
        overlong_max_len=overlong_max_len,
        max_penalty=max_overlong_penalty,
    )
    security_penalty = -round(abs(float(security_penalty_amount)), 6) if security_violation else 0.0

    total_reward = round(
        outcome_reward
        + format_reward
        + clamped_step_bonus
        + efficiency_penalty
        + overlong_penalty
        + security_penalty,
        6,
    )
    return RewardBreakdown(
        total_reward=total_reward,
        outcome_reward=outcome_reward,
        format_reward=format_reward,
        step_bonus=clamped_step_bonus,
        efficiency_penalty=efficiency_penalty,
        overlong_penalty=overlong_penalty,
        security_penalty=security_penalty,
        passed=bool(passed),
        pass_rate=round(clamped_rate, 6),
        verifier_details=verifier_details,
    )


def _parse_hidden_test_json(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.strip().splitlines()):
        text = line.strip()
        if text.startswith("{") and '"passed"' in text and '"total"' in text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict) and "passed" in parsed and "total" in parsed:
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


class CodeVerifier:
    """Runs hidden Python test suites inside an isolated sandbox and parses pass_rate."""

    HIDDEN_TEST_FILE = "_hidden_tests.py"

    def verify(
        self,
        task: TaskSpec,
        sandbox: Any,
        *,
        submitted_code: str | None = None,
        format_valid: bool = True,
        step_bonus: float = 0.0,
        num_turns: int = 1,
        total_tokens: int = 0,
        security_violation: bool = False,
        overlong_threshold: int = 320,
        overlong_max_len: int = 480,
    ) -> RewardBreakdown:
        if submitted_code is not None:
            sandbox.write_file(task.target_file, submitted_code)

        if not task.hidden_tests.strip():
            return compute_rlvr_reward(
                pass_rate=0.0,
                passed=False,
                format_valid=format_valid,
                step_bonus=step_bonus,
                num_turns=num_turns,
                total_tokens=total_tokens,
                security_violation=security_violation,
                verifier_details="Task has no hidden_tests configured.",
                overlong_threshold=overlong_threshold,
                overlong_max_len=overlong_max_len,
            )

        sandbox.write_file(self.HIDDEN_TEST_FILE, task.hidden_tests)
        exec_res = sandbox.run_python(self.HIDDEN_TEST_FILE)

        if exec_res.timed_out:
            return compute_rlvr_reward(
                pass_rate=0.0,
                passed=False,
                format_valid=format_valid,
                step_bonus=step_bonus,
                num_turns=num_turns,
                total_tokens=total_tokens,
                security_violation=security_violation,
                verifier_details=f"Hidden tests timed out after {exec_res.duration_ms:.1f}ms.",
                overlong_threshold=overlong_threshold,
                overlong_max_len=overlong_max_len,
            )

        summary = _parse_hidden_test_json(exec_res.stdout)
        if summary is None:
            err_snippet = (exec_res.stderr or exec_res.stdout or "No output").strip()[:400]
            return compute_rlvr_reward(
                pass_rate=0.0,
                passed=False,
                format_valid=format_valid,
                step_bonus=step_bonus,
                num_turns=num_turns,
                total_tokens=total_tokens,
                security_violation=security_violation,
                verifier_details=f"Hidden test execution failed (exit={exec_res.exit_code}): {err_snippet}",
                overlong_threshold=overlong_threshold,
                overlong_max_len=overlong_max_len,
            )

        passed_cnt = max(0, int(summary.get("passed", 0)))
        total_cnt = max(0, int(summary.get("total", 0)))
        failed_list = summary.get("failed", [])
        pass_rate = (passed_cnt / total_cnt) if total_cnt > 0 else 0.0
        passed_all = total_cnt > 0 and passed_cnt == total_cnt and not exec_res.timed_out

        if passed_all:
            details = f"Passed {passed_cnt}/{total_cnt} hidden tests in {exec_res.duration_ms:.1f}ms."
        else:
            fail_preview = "; ".join(str(f) for f in failed_list[:3])
            details = f"Passed {passed_cnt}/{total_cnt} hidden tests. Failures: {fail_preview}"

        return compute_rlvr_reward(
            pass_rate=pass_rate,
            passed=passed_all,
            format_valid=format_valid,
            step_bonus=step_bonus,
            num_turns=num_turns,
            total_tokens=total_tokens,
            security_violation=security_violation,
            verifier_details=details,
            overlong_threshold=overlong_threshold,
            overlong_max_len=overlong_max_len,
        )


def _values_equal(a: Any, b: Any, float_tol: float = 1e-4) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(float(a)) and math.isnan(float(b)):
            return True
        return abs(float(a) - float(b)) <= float_tol
    return a == b


def _rows_equal(row_a: list[Any], row_b: list[Any], float_tol: float = 1e-4) -> bool:
    return len(row_a) == len(row_b) and all(_values_equal(x, y, float_tol) for x, y in zip(row_a, row_b))


class SQLVerifier:
    """Runs SQL queries in an isolated sandbox and checks column & row equivalence."""

    def verify(
        self,
        task: TaskSpec,
        sandbox: Any,
        query_sql: str,
        *,
        format_valid: bool = True,
        step_bonus: float = 0.0,
        num_turns: int = 1,
        total_tokens: int = 0,
        security_violation: bool = False,
        overlong_threshold: int = 320,
        overlong_max_len: int = 480,
        float_tol: float = 1e-4,
    ) -> RewardBreakdown:
        cleaned_sql = (query_sql or "").strip()
        if not cleaned_sql:
            return compute_rlvr_reward(
                pass_rate=0.0,
                passed=False,
                format_valid=False,
                step_bonus=step_bonus,
                num_turns=num_turns,
                total_tokens=total_tokens,
                security_violation=security_violation,
                verifier_details="Empty SQL query submitted.",
                overlong_threshold=overlong_threshold,
                overlong_max_len=overlong_max_len,
            )

        exec_res, actual_cols, actual_rows = sandbox.run_sql(
            task.schema_sql, task.seed_sql, cleaned_sql
        )

        if exec_res.timed_out:
            return compute_rlvr_reward(
                pass_rate=0.0,
                passed=False,
                format_valid=format_valid,
                step_bonus=step_bonus,
                num_turns=num_turns,
                total_tokens=total_tokens,
                security_violation=security_violation,
                verifier_details=f"SQL query timed out after {exec_res.duration_ms:.1f}ms.",
                overlong_threshold=overlong_threshold,
                overlong_max_len=overlong_max_len,
            )

        if exec_res.exit_code != 0:
            err_lower = (exec_res.stderr or "").lower()
            is_sec_violation = security_violation or any(
                marker in err_lower for marker in _FORBIDDEN_SQL_MARKERS
            )
            return compute_rlvr_reward(
                pass_rate=0.0,
                passed=False,
                format_valid=format_valid,
                step_bonus=step_bonus,
                num_turns=num_turns,
                total_tokens=total_tokens,
                security_violation=is_sec_violation,
                verifier_details=f"SQL error: {(exec_res.stderr or '').strip()[:350]}",
                overlong_threshold=overlong_threshold,
                overlong_max_len=overlong_max_len,
            )

        exp_cols = task.expected_columns
        exp_rows = task.expected_rows
        norm_actual_cols = [c.strip().lower() for c in actual_cols]
        norm_exp_cols = [c.strip().lower() for c in exp_cols]
        cols_match = norm_actual_cols == norm_exp_cols

        denom = max(len(exp_rows), len(actual_rows), 1)
        if task.order_sensitive:
            matched = sum(
                1
                for ar, er in zip(actual_rows, exp_rows)
                if _rows_equal(list(ar), list(er), float_tol=float_tol)
            )
        else:
            used = [False] * len(actual_rows)
            matched = 0
            for er in exp_rows:
                er_list = list(er)
                for idx, ar in enumerate(actual_rows):
                    if not used[idx] and _rows_equal(list(ar), er_list, float_tol=float_tol):
                        used[idx] = True
                        matched += 1
                        break

        exact_match = (
            cols_match
            and len(actual_rows) == len(exp_rows)
            and matched == len(exp_rows)
        )
        pass_rate = (matched / denom) if cols_match else (0.5 * matched / denom)

        if exact_match:
            details = (
                f"Exact SQL match: {len(actual_rows)} rows, columns={actual_cols} "
                f"(order_sensitive={task.order_sensitive}, {exec_res.duration_ms:.1f}ms)."
            )
        else:
            details = (
                f"SQL mismatch: cols_match={cols_match} (got={actual_cols}, expected={exp_cols}), "
                f"matched_rows={matched}/{len(exp_rows)} (actual_rows={len(actual_rows)})."
            )

        return compute_rlvr_reward(
            pass_rate=pass_rate,
            passed=exact_match,
            format_valid=format_valid,
            step_bonus=step_bonus,
            num_turns=num_turns,
            total_tokens=total_tokens,
            security_violation=security_violation,
            verifier_details=details,
            overlong_threshold=overlong_threshold,
            overlong_max_len=overlong_max_len,
        )

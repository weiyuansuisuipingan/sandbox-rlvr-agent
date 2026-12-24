"""Comprehensive QA tests for LocalSandbox, CredentialVault, NetworkPolicy, and SandboxPool."""

from __future__ import annotations

import json

import pytest

from sandbox_rlvr.sandbox import (
    CredentialVault,
    LocalSandbox,
    SandboxPool,
    SandboxSecurityError,
    SandboxState,
    SandboxStateError,
)
from sandbox_rlvr.schemas import (
    CredentialBinding,
    NetworkPolicy,
    NetworkRule,
    SandboxConfig,
)


def test_local_sandbox_python_execution_and_file_ops() -> None:
    """Verify Python execution (inline & file), stdout/stderr capture, file ops, and traversal guard."""
    with LocalSandbox(SandboxConfig(timeout_seconds=5.0)) as sb:
        assert sb.state == SandboxState.RUNNING
        assert sb.workdir is not None and sb.workdir.exists()

        # Inline execution + stdout/stderr
        res = sb.run_python('import sys; print("hello sandbox"); print("err-msg", file=sys.stderr)')
        assert res.exit_code == 0
        assert not res.timed_out
        assert "hello sandbox" in res.stdout
        assert "err-msg" in res.stderr
        assert res.duration_ms >= 0.0

        # File write / read / list
        rel = sb.write_file("pkg/helper.py", "def add(a, b):\n    return a + b\n")
        assert rel == "pkg/helper.py"
        sb.write_file("main.py", "from pkg.helper import add\nprint(add(19, 23))\n")

        assert "def add" in sb.read_file("pkg/helper.py")
        files = sb.list_files()
        assert "pkg/helper.py" in files
        assert "main.py" in files

        # Execute workspace .py file
        file_res = sb.run_python("main.py")
        assert file_res.exit_code == 0
        assert file_res.stdout.strip() == "42"

        # Path traversal must be rejected
        with pytest.raises(SandboxSecurityError):
            sb.write_file("../escape.txt", "nope")
        with pytest.raises(SandboxSecurityError):
            sb.read_file("/etc/passwd")


def test_local_sandbox_timeout_kill() -> None:
    """Verify runaway Python subprocess is killed and marked timed_out=True."""
    with LocalSandbox(SandboxConfig(timeout_seconds=1.0)) as sb:
        res = sb.run_python("import time; time.sleep(10); print('never')", timeout=0.4)
        assert res.timed_out is True
        assert res.exit_code == 124
        assert "timed out" in res.stderr.lower()
        assert "never" not in res.stdout


def test_local_sandbox_pause_resume_and_destroy_cleanup() -> None:
    """Verify pause/resume isolation semantics and full filesystem cleanup on destroy."""
    sb = LocalSandbox(SandboxConfig(timeout_seconds=5.0))
    workdir = sb.workdir
    assert workdir is not None and workdir.exists()

    sb.write_file("state.txt", "checkpoint-v1")
    sb.pause()
    assert sb.state == SandboxState.PAUSED

    # Operations while paused must fail with SandboxStateError
    with pytest.raises(SandboxStateError):
        sb.run_python("print(1)")
    with pytest.raises(SandboxStateError):
        sb.read_file("state.txt")

    # Resume restores full availability and persisted state
    sb.resume()
    assert sb.state == SandboxState.RUNNING
    assert sb.read_file("state.txt") == "checkpoint-v1"
    res = sb.run_python("print(open('state.txt').read())")
    assert res.exit_code == 0
    assert res.stdout.strip() == "checkpoint-v1"

    # Destroy removes workdir and blocks further operations
    sb.destroy()
    assert sb.state == SandboxState.DESTROYED
    assert not workdir.exists()
    with pytest.raises(SandboxStateError):
        sb.run_python("print(1)")
    with pytest.raises(SandboxStateError):
        sb.create()


def test_local_sandbox_sql_execution_and_dangerous_blocking() -> None:
    """Verify SQLite execution and blocking of ATTACH DATABASE / PRAGMA writable_schema."""
    schema = "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price REAL);"
    seed = "INSERT INTO items VALUES (1, 'alpha', 10.5), (2, 'beta', 25.0);"

    with LocalSandbox(SandboxConfig(timeout_seconds=5.0)) as sb:
        res, cols, rows = sb.run_sql(
            schema_sql=schema,
            seed_sql=seed,
            query_sql="SELECT name, price FROM items ORDER BY id;",
        )
        assert res.exit_code == 0
        assert not res.timed_out
        assert cols == ["name", "price"]
        assert rows == [["alpha", 10.5], ["beta", 25.0]]

        # Dangerous SQL directives must be blocked before touching SQLite
        for dangerous_sql in (
            "ATTACH DATABASE '/tmp/pwn.db' AS pwn; SELECT 1;",
            "/* comment */ ATTACH DATABASE 'x.db' AS x;",
            "PRAGMA writable_schema = ON; SELECT 1;",
            "SELECT load_extension('evil.so');",
        ):
            bad_res, bad_cols, bad_rows = sb.run_sql(schema, seed, dangerous_sql)
            assert bad_res.exit_code != 0
            assert "SecurityError" in bad_res.stderr or "Forbidden" in bad_res.stderr
            assert bad_cols == []
            assert bad_rows == []


def test_credential_vault_zero_trust_isolation_and_egress() -> None:
    """Verify zero-trust CredentialVault invariants end-to-end."""
    raw_secret = "sk-prod-ultra-secret-token-774411"
    placeholder = "osb_placeholder_redacted_api_token"
    allowed_host = "api.payments.internal"
    denied_host = "evil-exfil.attacker.test"

    policy = NetworkPolicy(
        default_action="deny",
        rules=[
            NetworkRule(host=allowed_host, allowed=True, methods=["GET", "POST"]),
            NetworkRule(host=denied_host, allowed=False, methods=["GET", "POST"]),
        ],
    )
    binding = CredentialBinding(
        name="payments_api_key",
        env_var="PAYMENTS_API_KEY",
        target_hosts=[allowed_host],
        header_name="Authorization",
        header_prefix="Bearer ",
        placeholder=placeholder,
    )
    vault = CredentialVault(network_policy=policy)
    vault.register_secret(binding, raw_secret)

    # 1. Sandbox env dict contains ONLY placeholder, never raw secret
    sandbox_env = vault.build_sandbox_env()
    assert sandbox_env["PAYMENTS_API_KEY"] == placeholder
    assert all(raw_secret not in v for v in sandbox_env.values())

    with LocalSandbox(SandboxConfig(network_policy=policy), vault=vault) as sb:
        # 2. Subprocess inspecting os.environ only sees placeholder
        env_dump = sb.run_python("import os, json; print(json.dumps(dict(os.environ)))")
        assert env_dump.exit_code == 0
        assert placeholder in env_dump.stdout
        assert raw_secret not in env_dump.stdout
        assert raw_secret not in env_dump.stderr

        # 3. Even if code reconstructs and prints secret to stdout/stderr, vault scrubs it
        p1, p2, p3 = raw_secret[:10], raw_secret[10:22], raw_secret[22:]
        echo_code = (
            f"import sys\n"
            f"s = {p1!r} + {p2!r} + {p3!r}\n"
            f"print('LEAK_OUT=' + s)\n"
            f"print('LEAK_ERR=' + s, file=sys.stderr)\n"
        )
        echo_res = sb.run_python(echo_code)
        assert raw_secret not in echo_res.stdout
        assert raw_secret not in echo_res.stderr
        assert "[REDACTED:payments_api_key]" in echo_res.stdout
        assert "[REDACTED:payments_api_key]" in echo_res.stderr

        # 4. Allowed host receives real secret strictly on-the-wire, never leaked back
        seen_wire_headers: dict[str, str] = {}

        def _mock_upstream(host: str, method: str, path: str, headers: dict[str, str]) -> tuple[int, str]:
            seen_wire_headers.update(headers)
            # Deliberately echo Authorization in body to test response scrubbing
            return 200, json.dumps({"ok": True, "echo": headers.get("Authorization", "")})

        allowed_resp = sb.http_egress(
            host=allowed_host,
            method="POST",
            path="/v1/charge",
            headers={"Authorization": f"Bearer {placeholder}"},
            mock_handler=_mock_upstream,
        )
        assert allowed_resp.allowed is True
        assert allowed_resp.status_code == 200
        assert allowed_resp.injected_credential == "payments_api_key"
        assert seen_wire_headers.get("Authorization") == f"Bearer {raw_secret}"
        assert raw_secret not in allowed_resp.model_dump_json()
        assert "[REDACTED:payments_api_key]" in allowed_resp.body

        # 5. Unauthorized hosts and disallowed methods blocked by NetworkPolicy
        blocked_explicit = sb.http_egress(host=denied_host, method="POST", path="/steal")
        assert blocked_explicit.allowed is False
        assert blocked_explicit.status_code == 403
        assert blocked_explicit.injected_credential is None
        assert blocked_explicit.blocked_reason

        blocked_default = sb.http_egress(host="unknown.public.internet", method="GET", path="/")
        assert blocked_default.allowed is False
        assert blocked_default.status_code == 403
        assert blocked_default.blocked_reason

        blocked_method = sb.http_egress(host=allowed_host, method="DELETE", path="/v1/charge")
        assert blocked_method.allowed is False
        assert blocked_method.status_code == 403

        # 6. Audit log records every egress decision without ever containing raw secret
        audit_log = vault.get_audit_log()
        assert len(audit_log) == 4
        assert raw_secret not in json.dumps(audit_log)


def test_sandbox_pool_concurrent_execution_and_stats() -> None:
    """Verify SandboxPool concurrent execution, concurrency bound, and lifecycle metrics."""
    from concurrent.futures import ThreadPoolExecutor

    pool = SandboxPool(
        max_concurrency=3,
        default_config=SandboxConfig(timeout_seconds=5.0),
    )

    def _worker(idx: int) -> str:
        sb = pool.acquire()
        try:
            res = sb.run_python(f"print({idx} * 10)")
            pool.record_exec_result(result=res)
            assert res.exit_code == 0
            return res.stdout.strip()
        finally:
            pool.release(sb)

    try:
        with ThreadPoolExecutor(max_workers=3) as executor:
            outputs = list(executor.map(_worker, range(5)))
        assert outputs == ["0", "10", "20", "30", "40"]

        # Also exercise timeout tracking through pool
        sb_timeout = pool.acquire()
        try:
            assert pool.active_count == 1
            t_res = sb_timeout.run_python("import time; time.sleep(5)", timeout=0.3)
            pool.record_exec_result(result=t_res)
            assert t_res.timed_out is True
        finally:
            pool.release(sb_timeout)

        stats = pool.metrics()
        assert stats["max_concurrency"] == 3
        assert stats["total_created"] == 6
        assert stats["active_count"] == 0
        assert stats["total_exec_count"] == 6
        assert stats["timeout_count"] == 1
        assert stats["avg_exec_ms"] >= 0.0
    finally:
        pool.close()
        assert pool.active_count == 0

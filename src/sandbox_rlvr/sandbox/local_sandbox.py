"""Local isolated execution sandbox using per-instance temp directories and SQLite."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import uuid

from sandbox_rlvr.sandbox.credential_vault import CredentialVault
from sandbox_rlvr.sandbox.protocol import (
    BaseSandbox,
    SandboxSecurityError,
    SandboxState,
    SandboxStateError,
)
from sandbox_rlvr.schemas import EgressResponse, SandboxConfig, SandboxExecResult


_SQL_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_SQL_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_FORBIDDEN_SQL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ATTACH", re.compile(r"\bATTACH\b", re.IGNORECASE)),
    ("DETACH", re.compile(r"\bDETACH\b", re.IGNORECASE)),
    ("LOAD_EXTENSION", re.compile(r"\bLOAD_EXTENSION\b", re.IGNORECASE)),
    (
        "PRAGMA writable_schema",
        re.compile(r"\bPRAGMA\s+writable_schema\b", re.IGNORECASE),
    ),
    ("VACUUM INTO", re.compile(r"\bVACUUM\s+INTO\b", re.IGNORECASE)),
]


def _strip_sql_comments(sql: str) -> str:
    """Strip SQL block and line comments so dangerous directives cannot be obfuscated."""
    no_blocks = _SQL_BLOCK_COMMENT_RE.sub(" ", sql)
    return _SQL_LINE_COMMENT_RE.sub(" ", no_blocks)


def _check_forbidden_sql(sql: str) -> str | None:
    """Return the name of the first forbidden SQL directive found, or None if clean."""
    cleaned = _strip_sql_comments(sql)
    for label, pattern in _FORBIDDEN_SQL_PATTERNS:
        if pattern.search(cleaned):
            return label
    return None


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly to ``max_chars`` characters."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    suffix = "\n...[truncated]"
    if max_chars <= len(suffix):
        return text[:max_chars]
    return text[: max_chars - len(suffix)] + suffix


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    """Forcefully terminate a timed-out subprocess (and its children on Windows)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
        except Exception:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _handle_remove_readonly(func: Callable[..., Any], path: str, exc_info: Any) -> None:
    """Retry file deletion on Windows after clearing read-only attributes."""
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


class LocalSandbox(BaseSandbox):
    """Windows/POSIX local sandbox providing isolated temp workspaces, Python & SQL execution."""

    def __init__(
        self,
        config: SandboxConfig | None = None,
        vault: CredentialVault | None = None,
        sandbox_id: str | None = None,
        auto_create: bool = True,
    ) -> None:
        self.config: SandboxConfig = config or SandboxConfig()
        self.vault: CredentialVault = (
            vault
            if vault is not None
            else CredentialVault(network_policy=self.config.network_policy)
        )
        self.sandbox_id: str = sandbox_id or f"local-{uuid.uuid4().hex[:12]}"
        self._state: SandboxState = SandboxState.CREATED
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._workdir: Path | None = None
        self._snapshot: dict[str, bytes] | None = None

        if auto_create:
            self.create()

    @property
    def state(self) -> SandboxState:
        return self._state

    @property
    def workdir(self) -> Path | None:
        return self._workdir

    # ------------------------------------------------------------------
    # Lifecycle plane
    # ------------------------------------------------------------------

    def create(self) -> LocalSandbox:
        if self._state == SandboxState.RUNNING:
            return self
        if self._state == SandboxState.DESTROYED:
            raise SandboxStateError(
                f"Sandbox '{self.sandbox_id}' has been destroyed and cannot be re-created."
            )
        if self._state == SandboxState.PAUSED:
            self.resume()
            return self

        self._temp_dir = tempfile.TemporaryDirectory(prefix=f"osb_{self.sandbox_id}_")
        self._workdir = Path(self._temp_dir.name).resolve()
        self._state = SandboxState.RUNNING
        return self

    def pause(self) -> None:
        if self._state == SandboxState.PAUSED:
            return
        if self._state != SandboxState.RUNNING or self._workdir is None:
            raise SandboxStateError(
                f"Cannot pause sandbox '{self.sandbox_id}' in state '{self._state.value}'."
            )

        snapshot: dict[str, bytes] = {}
        for file_path in self._workdir.rglob("*"):
            if file_path.is_file() and "__pycache__" not in file_path.parts:
                rel = file_path.relative_to(self._workdir).as_posix()
                snapshot[rel] = file_path.read_bytes()

        self._snapshot = snapshot
        self._state = SandboxState.PAUSED

    def resume(self) -> None:
        if self._state == SandboxState.RUNNING:
            return
        if self._state != SandboxState.PAUSED:
            raise SandboxStateError(
                f"Cannot resume sandbox '{self.sandbox_id}' in state '{self._state.value}'."
            )

        if self._workdir is None or not self._workdir.exists():
            self._temp_dir = tempfile.TemporaryDirectory(prefix=f"osb_{self.sandbox_id}_")
            self._workdir = Path(self._temp_dir.name).resolve()

        if self._snapshot is not None:
            for rel, content in self._snapshot.items():
                dest = (self._workdir / rel).resolve()
                if dest.is_relative_to(self._workdir):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(content)

        self._snapshot = None
        self._state = SandboxState.RUNNING

    def destroy(self) -> None:
        if self._state == SandboxState.DESTROYED:
            return

        workdir = self._workdir
        temp_dir = self._temp_dir
        self._snapshot = None
        self._workdir = None
        self._temp_dir = None
        self._state = SandboxState.DESTROYED

        if temp_dir is not None:
            # On Windows, recently exited subprocesses can briefly hold directory locks.
            for attempt in range(4):
                try:
                    temp_dir.cleanup()
                    break
                except OSError:
                    gc.collect()
                    if workdir is not None and workdir.exists():
                        shutil.rmtree(workdir, onerror=_handle_remove_readonly)
                    if workdir is None or not workdir.exists():
                        break
                    time.sleep(0.05 * (attempt + 1))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_running(self) -> Path:
        if self._state == SandboxState.PAUSED:
            raise SandboxStateError(
                f"Sandbox '{self.sandbox_id}' is paused; call resume() before operations."
            )
        if self._state == SandboxState.DESTROYED:
            raise SandboxStateError(
                f"Sandbox '{self.sandbox_id}' has been destroyed."
            )
        if self._state == SandboxState.CREATED:
            self.create()
        assert self._workdir is not None
        return self._workdir

    def _resolve_workspace_path(self, rel_path: str) -> Path:
        workdir = self._ensure_running()
        cleaned = rel_path.strip().replace("\\", "/")
        if not cleaned or cleaned.startswith("/") or Path(cleaned).is_absolute():
            raise SandboxSecurityError(f"Path '{rel_path}' must be relative to sandbox root.")
        target = (workdir / cleaned).resolve()
        if not target.is_relative_to(workdir):
            raise SandboxSecurityError(f"Path traversal blocked: '{rel_path}'.")
        return target

    def _run_subprocess(
        self,
        cmd: list[str],
        timeout: float | None = None,
        stdin_text: str | None = None,
    ) -> SandboxExecResult:
        workdir = self._ensure_running()
        effective_timeout = (
            float(timeout) if timeout is not None else float(self.config.timeout_seconds)
        )
        env = self.vault.build_sandbox_env(extra_env={"PYTHONPATH": str(workdir)})

        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        t0 = time.perf_counter()
        timed_out = False
        exit_code = 0
        stdout_raw = ""
        stderr_raw = ""

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(workdir),
                env=env,
                stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=creationflags,
            )
            try:
                stdout_raw, stderr_raw = proc.communicate(
                    input=stdin_text,
                    timeout=effective_timeout,
                )
                exit_code = int(proc.returncode if proc.returncode is not None else 0)
            except subprocess.TimeoutExpired:
                timed_out = True
                _terminate_process_tree(proc)
                try:
                    out_partial, err_partial = proc.communicate(timeout=2.0)
                    stdout_raw = out_partial or ""
                    stderr_raw = err_partial or ""
                except Exception:
                    stdout_raw = ""
                    stderr_raw = ""
                timeout_msg = f"Execution timed out after {effective_timeout:.2f}s."
                stderr_raw = f"{stderr_raw}\n{timeout_msg}".strip() if stderr_raw else timeout_msg
                exit_code = 124
        except OSError as exc:
            exit_code = 127
            stderr_raw = f"Failed to execute command: {exc}"

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Scrub secrets BEFORE truncation so partial secrets can never survive a cut
        scrubbed_out = self.vault.scrub_output(stdout_raw)
        scrubbed_err = self.vault.scrub_output(stderr_raw)

        stdout = _truncate_text(scrubbed_out, self.config.max_output_chars)
        stderr = _truncate_text(scrubbed_err, self.config.max_output_chars)

        return SandboxExecResult(
            sandbox_id=self.sandbox_id,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_ms=duration_ms,
            egress_audit=self.vault.get_audit_log(),
        )

    # ------------------------------------------------------------------
    # Data plane
    # ------------------------------------------------------------------

    def write_file(self, path: str, content: str) -> str:
        target = self._resolve_workspace_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
        assert self._workdir is not None
        return target.relative_to(self._workdir).as_posix()

    def read_file(self, path: str) -> str:
        target = self._resolve_workspace_path(path)
        if not target.is_file():
            raise FileNotFoundError(f"File '{path}' not found in sandbox '{self.sandbox_id}'.")
        return target.read_text(encoding="utf-8")

    def list_files(self, subdir: str = "") -> list[str]:
        workdir = self._ensure_running()
        base = self._resolve_workspace_path(subdir) if subdir.strip() else workdir
        if not base.exists():
            return []
        files: list[str] = []
        for entry in base.rglob("*"):
            if entry.is_file() and "__pycache__" not in entry.parts:
                files.append(entry.relative_to(workdir).as_posix())
        return sorted(files)

    def run_python(
        self,
        code_or_file: str,
        args: list[str] | None = None,
        timeout: float | None = None,
    ) -> SandboxExecResult:
        workdir = self._ensure_running()
        extra_args = [str(a) for a in (args or [])]
        stripped = code_or_file.strip()

        is_file_target = False
        file_path: Path | None = None
        if "\n" not in stripped and stripped.endswith(".py"):
            try:
                candidate = self._resolve_workspace_path(stripped)
                if candidate.is_file():
                    is_file_target = True
                    file_path = candidate
            except SandboxSecurityError:
                is_file_target = False

        if is_file_target and file_path is not None:
            cmd = [sys.executable, "-u", str(file_path), *extra_args]
            return self._run_subprocess(cmd=cmd, timeout=timeout, stdin_text=None)

        # Inline code: run via stdin (`python -u - [args...]`) to avoid Windows CLI length limits
        cmd = [sys.executable, "-u", "-", *extra_args]
        return self._run_subprocess(cmd=cmd, timeout=timeout, stdin_text=code_or_file)

    def run_command(
        self,
        command: list[str] | str,
        timeout: float | None = None,
    ) -> SandboxExecResult:
        self._ensure_running()
        if isinstance(command, str):
            cmd_list = shlex.split(command, posix=True)
        else:
            cmd_list = [str(part) for part in command]
        if not cmd_list:
            return SandboxExecResult(
                sandbox_id=self.sandbox_id,
                exit_code=1,
                stderr="Empty command.",
                egress_audit=self.vault.get_audit_log(),
            )
        return self._run_subprocess(cmd=cmd_list, timeout=timeout)

    def run_sql(
        self,
        schema_sql: str,
        seed_sql: str,
        query_sql: str,
        timeout: float | None = None,
    ) -> tuple[SandboxExecResult, list[str], list[list[Any]]]:
        self._ensure_running()
        effective_timeout = (
            float(timeout) if timeout is not None else float(self.config.timeout_seconds)
        )
        t0 = time.perf_counter()

        # Block dangerous SQL statements before touching SQLite
        for label_scope, sql_text in (
            ("query_sql", query_sql),
            ("schema_sql", schema_sql),
            ("seed_sql", seed_sql),
        ):
            if not sql_text:
                continue
            forbidden = _check_forbidden_sql(sql_text)
            if forbidden is not None:
                duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err_msg = (
                    f"SecurityError: Forbidden SQL directive '{forbidden}' "
                    f"blocked in {label_scope}."
                )
                return (
                    SandboxExecResult(
                        sandbox_id=self.sandbox_id,
                        exit_code=1,
                        stdout="",
                        stderr=self.vault.scrub_output(err_msg),
                        timed_out=False,
                        duration_ms=duration_ms,
                        egress_audit=self.vault.get_audit_log(),
                    ),
                    [],
                    [],
                )

        conn = sqlite3.connect(":memory:")
        timed_out = False
        columns: list[str] = []
        rows: list[list[Any]] = []

        try:
            if schema_sql and schema_sql.strip():
                conn.executescript(schema_sql)
            if seed_sql and seed_sql.strip():
                conn.executescript(seed_sql)

            deadline = time.monotonic() + effective_timeout

            def _progress_guard() -> int:
                nonlocal timed_out
                if time.monotonic() > deadline:
                    timed_out = True
                    return 1
                return 0

            conn.set_progress_handler(_progress_guard, 1000)

            cursor = conn.cursor()
            cursor.execute(query_sql.strip())
            if cursor.description is not None:
                columns = [str(desc[0]) for desc in cursor.description]
                rows = [list(row) for row in cursor.fetchall()]

            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            preview = json.dumps(
                {"columns": columns, "row_count": len(rows), "rows": rows[:50]},
                default=str,
            )
            stdout = _truncate_text(
                self.vault.scrub_output(preview),
                self.config.max_output_chars,
            )
            result = SandboxExecResult(
                sandbox_id=self.sandbox_id,
                exit_code=0,
                stdout=stdout,
                stderr="",
                timed_out=False,
                duration_ms=duration_ms,
                egress_audit=self.vault.get_audit_log(),
            )
            return result, columns, rows

        except sqlite3.OperationalError as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            is_timeout = timed_out or "interrupted" in str(exc).lower()
            err_text = (
                f"SQL execution timed out after {effective_timeout:.2f}s."
                if is_timeout
                else f"SQL OperationalError: {exc}"
            )
            result = SandboxExecResult(
                sandbox_id=self.sandbox_id,
                exit_code=124 if is_timeout else 1,
                stdout="",
                stderr=_truncate_text(
                    self.vault.scrub_output(err_text),
                    self.config.max_output_chars,
                ),
                timed_out=is_timeout,
                duration_ms=duration_ms,
                egress_audit=self.vault.get_audit_log(),
            )
            return result, [], []

        except sqlite3.Error as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            result = SandboxExecResult(
                sandbox_id=self.sandbox_id,
                exit_code=1,
                stdout="",
                stderr=_truncate_text(
                    self.vault.scrub_output(f"SQL Error: {exc}"),
                    self.config.max_output_chars,
                ),
                timed_out=False,
                duration_ms=duration_ms,
                egress_audit=self.vault.get_audit_log(),
            )
            return result, [], []

        finally:
            conn.set_progress_handler(None, 0)
            conn.close()

    def http_egress(
        self,
        host: str,
        method: str = "GET",
        path: str = "/",
        headers: dict[str, str] | None = None,
        mock_handler: Callable[..., Any] | None = None,
    ) -> EgressResponse:
        self._ensure_running()
        return self.vault.egress_request(
            host=host,
            method=method,
            path=path,
            headers=headers,
            mock_handler=mock_handler,
        )

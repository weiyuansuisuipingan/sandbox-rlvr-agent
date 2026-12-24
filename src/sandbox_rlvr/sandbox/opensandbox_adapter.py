"""OpenSandbox Python SDK adapter with lazy imports and clean local fallback."""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import shlex
import time
from typing import Any, Callable
import uuid

from sandbox_rlvr.sandbox.credential_vault import CredentialVault
from sandbox_rlvr.sandbox.local_sandbox import LocalSandbox
from sandbox_rlvr.sandbox.protocol import (
    BaseSandbox,
    SandboxError,
    SandboxState,
    SandboxStateError,
)
from sandbox_rlvr.schemas import EgressResponse, SandboxConfig, SandboxExecResult


def _import_opensandbox_sdk() -> dict[str, Any] | None:
    """Lazily import official OpenSandbox SDK symbols if installed."""
    try:
        opensandbox_mod = importlib.import_module("opensandbox")
    except ImportError:
        return None

    sdk: dict[str, Any] = {
        "module": opensandbox_mod,
        "Sandbox": getattr(opensandbox_mod, "Sandbox", None),
        "NetworkPolicy": getattr(opensandbox_mod, "NetworkPolicy", None),
        "CredentialProxyConfig": getattr(opensandbox_mod, "CredentialProxyConfig", None),
    }

    # Check common submodule locations used by opensandbox SDK versions
    for submod_name in ("opensandbox.config", "opensandbox.models", "opensandbox.network"):
        try:
            submod = importlib.import_module(submod_name)
        except ImportError:
            continue
        if sdk["NetworkPolicy"] is None:
            sdk["NetworkPolicy"] = getattr(submod, "NetworkPolicy", None)
        if sdk["CredentialProxyConfig"] is None:
            sdk["CredentialProxyConfig"] = getattr(submod, "CredentialProxyConfig", None)

    return sdk


def is_opensandbox_available() -> bool:
    """Return True if the optional ``opensandbox`` Python SDK is installed."""
    sdk = _import_opensandbox_sdk()
    return sdk is not None and sdk.get("Sandbox") is not None


def _run_maybe_async(value: Any) -> Any:
    """Resolve an SDK return value whether it is synchronous or an awaitable."""
    if not asyncio.iscoroutine(value):
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(value)
    # If already inside an event loop, execute in a dedicated worker thread
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, value).result()


class OpenSandboxAdapter(BaseSandbox):
    """Adapter wrapping the official OpenSandbox Python SDK (``Sandbox.create``).

    Lazily imports ``opensandbox`` so the project works cleanly on local CPU/Windows
    environments without the SDK installed. When ``opensandbox`` is absent:
    - If ``fallback_to_local=True``: transparently delegates to ``LocalSandbox``.
    - If ``fallback_to_local=False``: raises a clear ``SandboxError`` with install steps.
    """

    def __init__(
        self,
        config: SandboxConfig | None = None,
        vault: CredentialVault | None = None,
        sandbox_id: str | None = None,
        image: str = "python:3.12-slim",
        fallback_to_local: bool = False,
        auto_create: bool = False,
    ) -> None:
        self.config: SandboxConfig = config or SandboxConfig(backend="opensandbox")
        self.vault: CredentialVault = (
            vault
            if vault is not None
            else CredentialVault(network_policy=self.config.network_policy)
        )
        self.sandbox_id: str = sandbox_id or f"osb-{uuid.uuid4().hex[:12]}"
        self.image: str = image
        self.fallback_to_local: bool = fallback_to_local
        self.using_fallback: bool = False

        self._state: SandboxState = SandboxState.CREATED
        self._remote: Any = None
        self._local_delegate: LocalSandbox | None = None

        if auto_create:
            self.create()

    @property
    def state(self) -> SandboxState:
        if self._local_delegate is not None:
            return self._local_delegate.state
        return self._state

    def build_sdk_payload(self) -> dict[str, Any]:
        """Build OpenSandbox SDK creation payload (NetworkPolicy + CredentialProxyConfig)."""
        proxy_spec = self.vault.to_opensandbox_proxy_spec()
        return {
            "image": self.image,
            "domain": self.config.opensandbox_domain or "http://localhost:8080",
            "timeout_seconds": self.config.timeout_seconds,
            "memory_limit_mb": self.config.memory_limit_mb,
            "env": self.vault.build_sandbox_env(),
            "network_policy": proxy_spec["network_policy"],
            "credential_proxy": {
                "bindings": proxy_spec["credential_bindings"],
            },
        }

    # ------------------------------------------------------------------
    # Lifecycle plane
    # ------------------------------------------------------------------

    def create(self) -> OpenSandboxAdapter:
        if self.state == SandboxState.RUNNING:
            return self
        if self.state == SandboxState.DESTROYED:
            raise SandboxStateError(
                f"OpenSandbox '{self.sandbox_id}' has been destroyed."
            )

        sdk = _import_opensandbox_sdk()
        if sdk is None or sdk.get("Sandbox") is None:
            if self.fallback_to_local:
                self.using_fallback = True
                self._local_delegate = LocalSandbox(
                    config=self.config.model_copy(update={"backend": "local"}),
                    vault=self.vault,
                    sandbox_id=self.sandbox_id,
                    auto_create=True,
                )
                self._state = SandboxState.RUNNING
                return self
            raise SandboxError(
                "Optional dependency 'opensandbox' is not installed. "
                "Install it with `pip install opensandbox` (or `pip install .[opensandbox]`), "
                "or switch SandboxConfig(backend='local') / pass fallback_to_local=True."
            )

        sandbox_cls = sdk["Sandbox"]
        net_policy_cls = sdk.get("NetworkPolicy")
        cred_proxy_cls = sdk.get("CredentialProxyConfig")
        payload = self.build_sdk_payload()

        create_kwargs: dict[str, Any] = {
            "image": self.image,
            "env": payload["env"],
        }
        if self.config.opensandbox_domain:
            create_kwargs["domain"] = self.config.opensandbox_domain
        if self.config.opensandbox_api_key:
            create_kwargs["api_key"] = self.config.opensandbox_api_key

        if net_policy_cls is not None:
            try:
                create_kwargs["network_policy"] = net_policy_cls(**payload["network_policy"])
            except Exception:
                create_kwargs["network_policy"] = payload["network_policy"]

        if cred_proxy_cls is not None:
            try:
                create_kwargs["credential_proxy"] = cred_proxy_cls(
                    **payload["credential_proxy"]
                )
            except Exception:
                create_kwargs["credential_proxy"] = payload["credential_proxy"]

        self._remote = _run_maybe_async(sandbox_cls.create(**create_kwargs))
        remote_id = getattr(self._remote, "id", None) or getattr(
            self._remote, "sandbox_id", None
        )
        if remote_id:
            self.sandbox_id = str(remote_id)
        self._state = SandboxState.RUNNING
        return self

    def pause(self) -> None:
        if self._local_delegate is not None:
            self._local_delegate.pause()
            self._state = SandboxState.PAUSED
            return
        if self._state != SandboxState.RUNNING:
            raise SandboxStateError(
                f"Cannot pause OpenSandbox '{self.sandbox_id}' in state '{self._state.value}'."
            )
        if self._remote is not None and hasattr(self._remote, "pause"):
            _run_maybe_async(self._remote.pause())
        self._state = SandboxState.PAUSED

    def resume(self) -> None:
        if self._local_delegate is not None:
            self._local_delegate.resume()
            self._state = SandboxState.RUNNING
            return
        if self._state != SandboxState.PAUSED:
            raise SandboxStateError(
                f"Cannot resume OpenSandbox '{self.sandbox_id}' in state '{self._state.value}'."
            )
        if self._remote is not None and hasattr(self._remote, "resume"):
            _run_maybe_async(self._remote.resume())
        self._state = SandboxState.RUNNING

    def destroy(self) -> None:
        if self._local_delegate is not None:
            self._local_delegate.destroy()
            self._local_delegate = None
            self._state = SandboxState.DESTROYED
            return
        if self._state == SandboxState.DESTROYED:
            return
        if self._remote is not None:
            for method_name in ("kill", "close", "destroy"):
                fn = getattr(self._remote, method_name, None)
                if callable(fn):
                    try:
                        _run_maybe_async(fn())
                    except Exception:
                        pass
                    break
            self._remote = None
        self._state = SandboxState.DESTROYED

    # ------------------------------------------------------------------
    # Data plane
    # ------------------------------------------------------------------

    def _ensure_ready(self) -> None:
        if self._state == SandboxState.CREATED:
            self.create()
        if self.state == SandboxState.PAUSED:
            raise SandboxStateError(
                f"OpenSandbox '{self.sandbox_id}' is paused; call resume() first."
            )
        if self.state == SandboxState.DESTROYED:
            raise SandboxStateError(f"OpenSandbox '{self.sandbox_id}' has been destroyed.")

    def write_file(self, path: str, content: str) -> str:
        self._ensure_ready()
        if self._local_delegate is not None:
            return self._local_delegate.write_file(path, content)
        files_api = getattr(self._remote, "files", None)
        if files_api is not None and hasattr(files_api, "write_file"):
            _run_maybe_async(files_api.write_file(path, content))
            return path
        encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
        py = (
            "import base64, pathlib; "
            f"p=pathlib.Path({path!r}); p.parent.mkdir(parents=True, exist_ok=True); "
            f"p.write_bytes(base64.b64decode({encoded!r}))"
        )
        self.run_python(py)
        return path

    def read_file(self, path: str) -> str:
        self._ensure_ready()
        if self._local_delegate is not None:
            return self._local_delegate.read_file(path)
        files_api = getattr(self._remote, "files", None)
        if files_api is not None and hasattr(files_api, "read_file"):
            return str(_run_maybe_async(files_api.read_file(path)))
        res = self.run_python(f"import pathlib; print(pathlib.Path({path!r}).read_text('utf-8'), end='')")
        if res.exit_code != 0:
            raise FileNotFoundError(f"Remote file '{path}' unreadable: {res.stderr}")
        return res.stdout

    def list_files(self, subdir: str = "") -> list[str]:
        self._ensure_ready()
        if self._local_delegate is not None:
            return self._local_delegate.list_files(subdir)
        res = self.run_python(
            "import json, pathlib; "
            f"base=pathlib.Path({subdir!r} or '.'); "
            "print(json.dumps(sorted(p.as_posix() for p in base.rglob('*') if p.is_file())))"
        )
        if res.exit_code != 0:
            return []
        return list(json.loads(res.stdout or "[]"))

    def run_command(
        self,
        command: list[str] | str,
        timeout: float | None = None,
    ) -> SandboxExecResult:
        self._ensure_ready()
        if self._local_delegate is not None:
            return self._local_delegate.run_command(command, timeout=timeout)

        cmd_str = command if isinstance(command, str) else shlex.join(command)
        effective_timeout = (
            float(timeout) if timeout is not None else float(self.config.timeout_seconds)
        )
        t0 = time.perf_counter()
        commands_api = getattr(self._remote, "commands", None)
        if commands_api is None or not hasattr(commands_api, "run"):
            raise SandboxError("OpenSandbox instance does not expose `commands.run`.")

        raw = _run_maybe_async(commands_api.run(cmd_str, timeout=effective_timeout))
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        stdout = self.vault.scrub_output(str(getattr(raw, "stdout", "") or ""))
        stderr = self.vault.scrub_output(str(getattr(raw, "stderr", "") or ""))
        exit_code = int(getattr(raw, "exit_code", 0) or 0)
        timed_out = bool(getattr(raw, "timed_out", False))

        return SandboxExecResult(
            sandbox_id=self.sandbox_id,
            exit_code=exit_code,
            stdout=stdout[: self.config.max_output_chars],
            stderr=stderr[: self.config.max_output_chars],
            timed_out=timed_out,
            duration_ms=duration_ms,
            egress_audit=self.vault.get_audit_log(),
        )

    def run_python(
        self,
        code_or_file: str,
        args: list[str] | None = None,
        timeout: float | None = None,
    ) -> SandboxExecResult:
        self._ensure_ready()
        if self._local_delegate is not None:
            return self._local_delegate.run_python(code_or_file, args=args, timeout=timeout)

        extra_args = [str(a) for a in (args or [])]
        if "\n" not in code_or_file.strip() and code_or_file.strip().endswith(".py"):
            cmd = ["python3", "-u", code_or_file.strip(), *extra_args]
            return self.run_command(cmd, timeout=timeout)

        encoded = base64.b64encode(code_or_file.encode("utf-8")).decode("ascii")
        runner = (
            "import base64; "
            f"exec(compile(base64.b64decode({encoded!r}).decode('utf-8'), '<sandbox>', 'exec'))"
        )
        return self.run_command(["python3", "-u", "-c", runner, *extra_args], timeout=timeout)

    def run_sql(
        self,
        schema_sql: str,
        seed_sql: str,
        query_sql: str,
        timeout: float | None = None,
    ) -> tuple[SandboxExecResult, list[str], list[list[Any]]]:
        self._ensure_ready()
        if self._local_delegate is not None:
            return self._local_delegate.run_sql(
                schema_sql=schema_sql,
                seed_sql=seed_sql,
                query_sql=query_sql,
                timeout=timeout,
            )

        payload = json.dumps(
            {
                "schema_sql": schema_sql,
                "seed_sql": seed_sql,
                "query_sql": query_sql,
            }
        )
        script = (
            "import json, sqlite3\n"
            f"p = json.loads({payload!r})\n"
            "conn = sqlite3.connect(':memory:')\n"
            "if p['schema_sql'].strip(): conn.executescript(p['schema_sql'])\n"
            "if p['seed_sql'].strip(): conn.executescript(p['seed_sql'])\n"
            "cur = conn.cursor()\n"
            "cur.execute(p['query_sql'])\n"
            "cols = [d[0] for d in cur.description] if cur.description else []\n"
            "rows = [list(r) for r in cur.fetchall()] if cur.description else []\n"
            "print(json.dumps({'columns': cols, 'rows': rows}, default=str))\n"
        )
        exec_res = self.run_python(script, timeout=timeout)
        if exec_res.exit_code != 0:
            return exec_res, [], []
        parsed = json.loads(exec_res.stdout or "{}")
        return exec_res, list(parsed.get("columns", [])), list(parsed.get("rows", []))

    def http_egress(
        self,
        host: str,
        method: str = "GET",
        path: str = "/",
        headers: dict[str, str] | None = None,
        mock_handler: Callable[..., Any] | None = None,
    ) -> EgressResponse:
        self._ensure_ready()
        if self._local_delegate is not None:
            return self._local_delegate.http_egress(
                host=host,
                method=method,
                path=path,
                headers=headers,
                mock_handler=mock_handler,
            )
        return self.vault.egress_request(
            host=host,
            method=method,
            path=path,
            headers=headers,
            mock_handler=mock_handler,
        )


def create_sandbox(
    config: SandboxConfig | None = None,
    vault: CredentialVault | None = None,
    fallback_to_local: bool = True,
) -> BaseSandbox:
    """Factory creating a ready-to-use sandbox backend from ``SandboxConfig``."""
    cfg = config or SandboxConfig()
    if cfg.backend == "local":
        return LocalSandbox(config=cfg, vault=vault, auto_create=True)

    if cfg.backend == "opensandbox":
        adapter = OpenSandboxAdapter(
            config=cfg,
            vault=vault,
            fallback_to_local=fallback_to_local,
            auto_create=False,
        )
        return adapter.create()

    if cfg.backend == "docker":
        if fallback_to_local:
            return LocalSandbox(
                config=cfg.model_copy(update={"backend": "local"}),
                vault=vault,
                auto_create=True,
            )
        raise SandboxError(
            "Docker backend requires an external Docker runtime or OpenSandbox server. "
            "Use backend='local', backend='opensandbox', or fallback_to_local=True."
        )

    raise SandboxError(f"Unsupported sandbox backend: {cfg.backend!r}")

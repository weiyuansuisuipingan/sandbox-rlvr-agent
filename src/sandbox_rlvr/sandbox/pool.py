"""Async concurrency-bounded SandboxPool with lifecycle metrics and cleanup."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import threading
import time
from typing import Any, AsyncIterator, Callable, TypeVar

from sandbox_rlvr.sandbox.credential_vault import CredentialVault
from sandbox_rlvr.sandbox.opensandbox_adapter import create_sandbox
from sandbox_rlvr.sandbox.protocol import BaseSandbox
from sandbox_rlvr.schemas import SandboxConfig, SandboxExecResult


T = TypeVar("T")


class SandboxPool:
    """Manages bounded concurrent sandboxes with asyncio.Semaphore and lifecycle metrics."""

    def __init__(
        self,
        max_concurrency: int = 8,
        default_config: SandboxConfig | None = None,
        default_vault: CredentialVault | None = None,
        vault_factory: Callable[[], CredentialVault] | None = None,
        fallback_to_local: bool = True,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1.")
        self.max_concurrency: int = max_concurrency
        self.default_config: SandboxConfig = default_config or SandboxConfig()
        self._default_vault: CredentialVault | None = default_vault
        self._vault_factory: Callable[[], CredentialVault] | None = vault_factory
        self._fallback_to_local: bool = fallback_to_local

        self._metrics_lock = threading.Lock()
        self._active_sandboxes: dict[str, BaseSandbox] = {}
        self._total_created: int = 0
        self._active_count: int = 0
        self._timeout_count: int = 0
        self._total_exec_count: int = 0
        self._total_exec_ms: float = 0.0

        # Track asyncio.Semaphore per running event loop for safe reuse across asyncio.run() calls
        self._sem_loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._sem_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
            self._sem_loop = loop
        return self._semaphore

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    @property
    def total_created(self) -> int:
        with self._metrics_lock:
            return self._total_created

    @property
    def active_count(self) -> int:
        with self._metrics_lock:
            return self._active_count

    @property
    def timeout_count(self) -> int:
        with self._metrics_lock:
            return self._timeout_count

    @property
    def avg_exec_ms(self) -> float:
        with self._metrics_lock:
            if self._total_exec_count == 0:
                return 0.0
            return round(self._total_exec_ms / self._total_exec_count, 2)

    def metrics(self) -> dict[str, Any]:
        """Return a snapshot dictionary of pool lifecycle & latency metrics."""
        with self._metrics_lock:
            avg_ms = (
                round(self._total_exec_ms / self._total_exec_count, 2)
                if self._total_exec_count > 0
                else 0.0
            )
            return {
                "max_concurrency": self.max_concurrency,
                "total_created": self._total_created,
                "active_count": self._active_count,
                "timeout_count": self._timeout_count,
                "total_exec_count": self._total_exec_count,
                "avg_exec_ms": avg_ms,
            }

    def record_exec_result(
        self,
        result: SandboxExecResult | None = None,
        duration_ms: float | None = None,
        timed_out: bool = False,
    ) -> None:
        """Record execution duration and timeout statistics into pool metrics."""
        with self._metrics_lock:
            self._total_exec_count += 1
            if result is not None:
                self._total_exec_ms += float(result.duration_ms)
                if result.timed_out:
                    self._timeout_count += 1
            else:
                if duration_ms is not None:
                    self._total_exec_ms += float(duration_ms)
                if timed_out:
                    self._timeout_count += 1

    # ------------------------------------------------------------------
    # Sandbox lifecycle
    # ------------------------------------------------------------------

    def _resolve_vault(self, vault: CredentialVault | None) -> CredentialVault | None:
        if vault is not None:
            return vault
        if self._vault_factory is not None:
            return self._vault_factory()
        return self._default_vault

    def acquire(
        self,
        config: SandboxConfig | None = None,
        vault: CredentialVault | None = None,
    ) -> BaseSandbox:
        """Create and track a new sandbox instance."""
        cfg = config or self.default_config
        resolved_vault = self._resolve_vault(vault)
        sandbox = create_sandbox(
            config=cfg,
            vault=resolved_vault,
            fallback_to_local=self._fallback_to_local,
        )
        with self._metrics_lock:
            self._total_created += 1
            self._active_count += 1
            self._active_sandboxes[sandbox.sandbox_id] = sandbox
        return sandbox

    def release(self, sandbox: BaseSandbox) -> None:
        """Destroy a sandbox and remove it from active pool tracking."""
        try:
            sandbox.destroy()
        finally:
            with self._metrics_lock:
                removed = self._active_sandboxes.pop(sandbox.sandbox_id, None)
                if removed is not None:
                    self._active_count = max(0, self._active_count - 1)

    @asynccontextmanager
    async def checkout(
        self,
        config: SandboxConfig | None = None,
        vault: CredentialVault | None = None,
    ) -> AsyncIterator[BaseSandbox]:
        """Async context manager acquiring a concurrency slot and sandbox."""
        sem = self._get_semaphore()
        async with sem:
            sandbox = await asyncio.to_thread(self.acquire, config, vault)
            try:
                yield sandbox
            finally:
                await asyncio.to_thread(self.release, sandbox)

    async def run_in_sandbox(
        self,
        fn: Callable[[BaseSandbox], T],
        config: SandboxConfig | None = None,
        vault: CredentialVault | None = None,
    ) -> T:
        """Run a blocking callable inside a dedicated sandbox off the event loop."""
        sem = self._get_semaphore()

        def _execute() -> T:
            sandbox = self.acquire(config=config, vault=vault)
            t0 = time.perf_counter()
            try:
                output = fn(sandbox)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                if isinstance(output, SandboxExecResult):
                    self.record_exec_result(result=output)
                elif (
                    isinstance(output, tuple)
                    and len(output) > 0
                    and isinstance(output[0], SandboxExecResult)
                ):
                    self.record_exec_result(result=output[0])
                else:
                    self.record_exec_result(duration_ms=elapsed_ms, timed_out=False)
                return output
            finally:
                self.release(sandbox)

        async with sem:
            return await asyncio.to_thread(_execute)

    def close(self) -> None:
        """Destroy all currently active sandboxes tracked by this pool."""
        with self._metrics_lock:
            sandboxes = list(self._active_sandboxes.values())
            self._active_sandboxes.clear()
            self._active_count = 0
        for sb in sandboxes:
            try:
                sb.destroy()
            except Exception:
                pass

    async def aclose(self) -> None:
        """Async cleanup helper."""
        await asyncio.to_thread(self.close)

    def __enter__(self) -> SandboxPool:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> SandboxPool:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()

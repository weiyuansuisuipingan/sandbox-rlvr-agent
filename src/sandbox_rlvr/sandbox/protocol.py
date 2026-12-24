"""Abstract protocol and lifecycle contracts for isolated execution sandboxes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Callable

from sandbox_rlvr.schemas import EgressResponse, SandboxConfig, SandboxExecResult


class SandboxState(str, Enum):
    """Lifecycle states of an isolated sandbox instance."""

    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    DESTROYED = "destroyed"


class SandboxError(RuntimeError):
    """Base exception for sandbox runtime failures."""


class SandboxStateError(SandboxError):
    """Raised when an operation is invalid for the current sandbox lifecycle state."""


class SandboxSecurityError(SandboxError):
    """Raised when a sandbox security boundary is violated."""


class BaseSandbox(ABC):
    """OpenSandbox-inspired abstract interface separating lifecycle and data planes."""

    sandbox_id: str
    config: SandboxConfig

    @property
    @abstractmethod
    def state(self) -> SandboxState:
        """Current lifecycle state of the sandbox."""

    # ------------------------------------------------------------------
    # Lifecycle plane
    # ------------------------------------------------------------------

    @abstractmethod
    def create(self) -> BaseSandbox:
        """Provision the isolated execution environment and enter RUNNING state."""

    @abstractmethod
    def pause(self) -> None:
        """Pause execution and snapshot mutable workspace state."""

    @abstractmethod
    def resume(self) -> None:
        """Resume a paused sandbox and restore workspace availability."""

    @abstractmethod
    def destroy(self) -> None:
        """Terminate resources and clean up workspace state."""

    # ------------------------------------------------------------------
    # Data plane
    # ------------------------------------------------------------------

    @abstractmethod
    def write_file(self, path: str, content: str) -> str:
        """Write UTF-8 text to a relative path inside the sandbox workspace."""

    @abstractmethod
    def read_file(self, path: str) -> str:
        """Read UTF-8 text from a relative path inside the sandbox workspace."""

    @abstractmethod
    def list_files(self, subdir: str = "") -> list[str]:
        """List workspace files relative to the sandbox root."""

    @abstractmethod
    def run_python(
        self,
        code_or_file: str,
        args: list[str] | None = None,
        timeout: float | None = None,
    ) -> SandboxExecResult:
        """Execute Python code or a workspace .py file inside the isolated sandbox."""

    @abstractmethod
    def run_command(
        self,
        command: list[str] | str,
        timeout: float | None = None,
    ) -> SandboxExecResult:
        """Execute a subprocess command inside the isolated sandbox."""

    @abstractmethod
    def run_sql(
        self,
        schema_sql: str,
        seed_sql: str,
        query_sql: str,
        timeout: float | None = None,
    ) -> tuple[SandboxExecResult, list[str], list[list[Any]]]:
        """Execute a SQL query against an isolated SQLite database."""

    @abstractmethod
    def http_egress(
        self,
        host: str,
        method: str = "GET",
        path: str = "/",
        headers: dict[str, str] | None = None,
        mock_handler: Callable[..., Any] | None = None,
    ) -> EgressResponse:
        """Perform a policy-checked outbound HTTP request through the Credential Vault."""

    # ------------------------------------------------------------------
    # Context manager helpers
    # ------------------------------------------------------------------

    def __enter__(self) -> BaseSandbox:
        if self.state == SandboxState.CREATED:
            self.create()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.destroy()

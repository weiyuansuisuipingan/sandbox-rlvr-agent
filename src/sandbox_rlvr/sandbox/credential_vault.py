"""OpenSandbox-inspired Credential Vault & Egress Policy enforcement plane.

Key security invariants:
1. Real secret values live strictly on the host side inside ``CredentialVault``.
2. Sandbox processes only receive dummy placeholders (``binding.placeholder``) in env vars.
3. Outbound HTTP egress is default-deny; only allowlisted host + method rules pass.
4. Real credentials are injected strictly on-the-wire for matching ``target_hosts`` and are
   never returned in ``EgressResponse``, stdout/stderr, or structured audit logs.
"""

from __future__ import annotations

from datetime import datetime, timezone
import fnmatch
import inspect
import json
import os
import sys
import threading
from typing import Any, Callable
from urllib.parse import urlparse

from sandbox_rlvr.schemas import CredentialBinding, EgressResponse, NetworkPolicy


_SAFE_WINDOWS_ENV_KEYS = (
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "OS",
)

_SAFE_POSIX_ENV_KEYS = (
    "LANG",
    "LC_ALL",
    "TMPDIR",
)


def _normalize_host(raw_host: str) -> str:
    """Extract lowercase hostname (with optional port) from a host string or URL."""
    text = raw_host.strip()
    if "://" in text:
        parsed = urlparse(text)
        text = parsed.netloc or parsed.path
    text = text.split("/", 1)[0].strip().lower()
    return text


def _host_matches(pattern: str, host: str) -> bool:
    """Match a host against an exact host or wildcard pattern (e.g. ``*.api.example.com``)."""
    norm_pattern = _normalize_host(pattern)
    norm_host = _normalize_host(host)
    if not norm_pattern or not norm_host:
        return False

    # Compare without port if the pattern omits a port
    host_no_port = norm_host.split(":", 1)[0] if ":" not in norm_pattern else norm_host

    if norm_pattern == host_no_port:
        return True
    if norm_pattern.startswith("*."):
        suffix = norm_pattern[1:]  # ".example.com"
        return host_no_port.endswith(suffix) and len(host_no_port) > len(suffix)
    return fnmatch.fnmatch(host_no_port, norm_pattern)


class CredentialVault:
    """Host-side secret store, placeholder injector, egress proxy, and output scrubber."""

    def __init__(
        self,
        network_policy: NetworkPolicy | None = None,
        secrets: list[tuple[CredentialBinding, str]] | None = None,
    ) -> None:
        self.network_policy: NetworkPolicy = network_policy or NetworkPolicy()
        self._lock = threading.RLock()
        self._bindings: dict[str, CredentialBinding] = {}
        self._secrets: dict[str, str] = {}
        self._audit_log: list[dict[str, Any]] = []

        if secrets:
            for binding, secret_value in secrets:
                self.register_secret(binding, secret_value)

    def __repr__(self) -> str:
        with self._lock:
            names = sorted(self._bindings.keys())
        return (
            f"CredentialVault(default_action={self.network_policy.default_action!r}, "
            f"rules={len(self.network_policy.rules)}, bindings={names!r})"
        )

    def register_secret(self, binding: CredentialBinding, secret_value: str) -> None:
        """Register a host-side secret bound to target hosts and a sandbox placeholder."""
        if not binding.name or not binding.name.strip():
            raise ValueError("CredentialBinding.name must be non-empty.")
        if not binding.env_var or not binding.env_var.strip():
            raise ValueError("CredentialBinding.env_var must be non-empty.")
        if not isinstance(secret_value, str) or not secret_value:
            raise ValueError("secret_value must be a non-empty string.")

        with self._lock:
            self._bindings[binding.name] = binding.model_copy(deep=True)
            self._secrets[binding.name] = secret_value

    def list_bindings(self) -> list[CredentialBinding]:
        """Return copies of registered credential bindings (never includes raw secrets)."""
        with self._lock:
            return [b.model_copy(deep=True) for b in self._bindings.values()]

    def get_audit_log(self) -> list[dict[str, Any]]:
        """Return a shallow copy of structured egress audit records."""
        with self._lock:
            return [dict(entry) for entry in self._audit_log]

    def clear_audit_log(self) -> None:
        """Clear accumulated egress audit records."""
        with self._lock:
            self._audit_log.clear()

    def build_sandbox_env(self, extra_env: dict[str, str] | None = None) -> dict[str, str]:
        """Build a minimal sanitized environment exposing ONLY dummy placeholders.

        Real host credentials and arbitrary host environment variables are never leaked
        into the sandbox process environment.
        """
        env: dict[str, str] = {}

        if os.name == "nt":
            for key in _SAFE_WINDOWS_ENV_KEYS:
                val = os.environ.get(key)
                if val:
                    env[key] = val
            py_dir = os.path.dirname(sys.executable)
            sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
            path_parts = [
                py_dir,
                os.path.join(py_dir, "Scripts"),
                os.path.join(sys_root, "System32"),
                sys_root,
            ]
            env["PATH"] = os.pathsep.join(p for p in path_parts if p)
        else:
            for key in _SAFE_POSIX_ENV_KEYS:
                val = os.environ.get(key)
                if val:
                    env[key] = val
            py_dir = os.path.dirname(sys.executable)
            env["PATH"] = os.pathsep.join([py_dir, "/usr/local/bin", "/usr/bin", "/bin"])

        # Enforce deterministic UTF-8 Python behavior inside sandboxes
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        with self._lock:
            protected_vars = {b.env_var: b.placeholder for b in self._bindings.values()}

            if extra_env:
                for key, value in extra_env.items():
                    if key in protected_vars:
                        continue
                    env[str(key)] = self.scrub_output(str(value))

            # Placeholders always win for registered credential env vars
            for env_var, placeholder in protected_vars.items():
                env[env_var] = placeholder

        return env

    def scrub_output(self, text: str) -> str:
        """Redact any accidental occurrences of registered secret values from text."""
        if not text:
            return text
        with self._lock:
            if not self._secrets:
                return text
            # Replace longer secrets first to avoid partial substring collisions
            items = sorted(
                self._secrets.items(),
                key=lambda kv: len(kv[1]),
                reverse=True,
            )

        scrubbed = text
        for name, secret in items:
            if secret and secret in scrubbed:
                scrubbed = scrubbed.replace(secret, f"[REDACTED:{name}]")
        return scrubbed

    def _evaluate_policy(self, host: str, method: str) -> tuple[bool, str | None]:
        """Evaluate NetworkPolicy rules for the given host and HTTP method."""
        norm_host = _normalize_host(host)
        norm_method = method.strip().upper()

        for rule in self.network_policy.rules:
            if _host_matches(rule.host, norm_host):
                if not rule.allowed:
                    return False, f"Host '{norm_host}' is explicitly denied by network policy."
                allowed_methods = [m.strip().upper() for m in rule.methods]
                if allowed_methods and norm_method not in allowed_methods:
                    return (
                        False,
                        f"Method '{norm_method}' is not permitted for host '{norm_host}' "
                        f"(allowed: {allowed_methods}).",
                    )
                return True, None

        if self.network_policy.default_action == "allow":
            return True, None
        return False, f"Host '{norm_host}' denied by default-deny network policy."

    def _find_binding_for_host(self, host: str) -> CredentialBinding | None:
        norm_host = _normalize_host(host)
        with self._lock:
            for binding in self._bindings.values():
                if any(_host_matches(target, norm_host) for target in binding.target_hosts):
                    return binding
        return None

    def _invoke_mock_handler(
        self,
        mock_handler: Callable[..., Any],
        host: str,
        method: str,
        path: str,
        wire_headers: dict[str, str],
    ) -> tuple[int, str]:
        """Invoke a user-supplied mock handler with on-the-wire headers."""
        sig = inspect.signature(mock_handler)
        params = list(sig.parameters.values())
        param_names = {p.name for p in params}
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

        if has_var_kw or {"host", "method", "path", "headers"}.issubset(param_names):
            result = mock_handler(
                host=host,
                method=method,
                path=path,
                headers=dict(wire_headers),
            )
        elif len(params) == 1:
            result = mock_handler(
                {
                    "host": host,
                    "method": method,
                    "path": path,
                    "headers": dict(wire_headers),
                }
            )
        else:
            result = mock_handler(host, method, path, dict(wire_headers))

        if isinstance(result, EgressResponse):
            return result.status_code, result.body
        if isinstance(result, tuple) and len(result) == 2:
            return int(result[0]), str(result[1])
        if isinstance(result, dict):
            return int(result.get("status_code", 200)), str(result.get("body", ""))
        return 200, str(result)

    def egress_request(
        self,
        host: str,
        method: str = "GET",
        path: str = "/",
        headers: dict[str, str] | None = None,
        mock_handler: Callable[..., Any] | None = None,
    ) -> EgressResponse:
        """Enforce network policy, inject credential on-the-wire if bound, and audit."""
        norm_host = _normalize_host(host)
        norm_method = method.strip().upper()
        norm_path = path if path.startswith("/") else f"/{path}"
        timestamp = datetime.now(timezone.utc).isoformat()

        allowed, blocked_reason = self._evaluate_policy(norm_host, norm_method)

        if not allowed:
            audit_event = {
                "timestamp": timestamp,
                "host": norm_host,
                "method": norm_method,
                "path": norm_path,
                "allowed": False,
                "status_code": 403,
                "injected_credential": None,
                "blocked_reason": blocked_reason,
            }
            with self._lock:
                self._audit_log.append(audit_event)
            return EgressResponse(
                allowed=False,
                status_code=403,
                host=norm_host,
                injected_credential=None,
                body="",
                blocked_reason=blocked_reason,
            )

        wire_headers: dict[str, str] = dict(headers or {})
        binding = self._find_binding_for_host(norm_host)
        injected_name: str | None = None
        placeholder_replaced = False

        if binding is not None:
            with self._lock:
                secret_value = self._secrets.get(binding.name)
            if secret_value is not None:
                # Replace any placeholder occurrences in caller headers for this bound host
                for hk, hv in list(wire_headers.items()):
                    if binding.placeholder and binding.placeholder in hv:
                        wire_headers[hk] = hv.replace(binding.placeholder, secret_value)
                        placeholder_replaced = True

                # Ensure canonical credential header is injected on the wire
                existing_key = next(
                    (k for k in wire_headers if k.lower() == binding.header_name.lower()),
                    None,
                )
                header_key = existing_key or binding.header_name
                wire_headers[header_key] = f"{binding.header_prefix}{secret_value}"
                injected_name = binding.name

        if mock_handler is not None:
            status_code, raw_body = self._invoke_mock_handler(
                mock_handler=mock_handler,
                host=norm_host,
                method=norm_method,
                path=norm_path,
                wire_headers=wire_headers,
            )
        else:
            status_code = 200
            raw_body = json.dumps(
                {
                    "ok": True,
                    "host": norm_host,
                    "method": norm_method,
                    "path": norm_path,
                    "authenticated": injected_name is not None,
                    "credential": injected_name,
                }
            )

        # Always scrub response body before returning to the sandbox/caller
        safe_body = self.scrub_output(raw_body)

        audit_event = {
            "timestamp": timestamp,
            "host": norm_host,
            "method": norm_method,
            "path": norm_path,
            "allowed": True,
            "status_code": status_code,
            "injected_credential": injected_name,
            "placeholder_replaced": placeholder_replaced,
            "blocked_reason": None,
        }
        with self._lock:
            self._audit_log.append(audit_event)

        return EgressResponse(
            allowed=True,
            status_code=status_code,
            host=norm_host,
            injected_credential=injected_name,
            body=safe_body,
            blocked_reason=None,
        )

    def to_opensandbox_proxy_spec(self) -> dict[str, Any]:
        """Export non-secret policy & credential binding metadata for OpenSandbox adapter."""
        with self._lock:
            bindings = [
                {
                    "name": b.name,
                    "env_var": b.env_var,
                    "target_hosts": list(b.target_hosts),
                    "header_name": b.header_name,
                    "header_prefix": b.header_prefix,
                    "placeholder": b.placeholder,
                }
                for b in self._bindings.values()
            ]
        return {
            "network_policy": self.network_policy.model_dump(),
            "credential_bindings": bindings,
        }

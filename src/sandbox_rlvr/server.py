"""FastAPI Server + Interactive Sandbox-RLVR Workbench (default port 1955)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from sandbox_rlvr import __version__
from sandbox_rlvr.schemas import (
    CredentialBinding,
    NetworkPolicy,
    NetworkRule,
    SandboxConfig,
    SandboxExecResult,
    TaskDomain,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_METRICS_PATH = DEFAULT_OUTPUTS_DIR / "ablation_metrics.json"


class SandboxExecuteRequest(BaseModel):
    mode: Literal["python", "sql"] = "python"
    code: str = ""
    schema_sql: str = ""
    seed_sql: str = ""
    query_sql: str = ""
    task_id: str | None = None
    timeout_seconds: float = Field(default=5.0, ge=0.5, le=30.0)


class SandboxExecuteResponse(SandboxExecResult):
    mode: Literal["python", "sql"] = "python"
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)


class AblationRunRequest(BaseModel):
    steps: int = Field(default=6, ge=1, le=50)
    group_size: int = Field(default=4, ge=2, le=16)
    seed: int = 42
    quick: bool = True
    algorithms: list[str] | None = None


def _get_registry():
    from sandbox_rlvr.envs import build_default_registry

    return build_default_registry()


def _create_credential_vault(policy: NetworkPolicy):
    from sandbox_rlvr.sandbox import CredentialVault

    sig = inspect.signature(CredentialVault.__init__)
    params = list(sig.parameters.keys())
    if "network_policy" in params:
        return CredentialVault(network_policy=policy)
    if "policy" in params:
        return CredentialVault(policy=policy)
    if len(params) >= 2:
        return CredentialVault(policy)
    return CredentialVault()


def _create_local_sandbox(config: SandboxConfig, vault: Any = None):
    from sandbox_rlvr.sandbox import LocalSandbox

    sig = inspect.signature(LocalSandbox.__init__)
    params = list(sig.parameters.keys())
    kwargs: dict[str, Any] = {}
    if "config" in params:
        kwargs["config"] = config
    if "vault" in params:
        kwargs["vault"] = vault
    elif "credential_vault" in params:
        kwargs["credential_vault"] = vault
    sandbox = LocalSandbox(**kwargs) if kwargs else LocalSandbox(config)
    if hasattr(sandbox, "create") and getattr(sandbox, "state", None) in (None, "init", "created", "destroyed"):
        try:
            sandbox.create()
        except Exception:
            pass
    return sandbox


def run_vault_demo() -> dict[str, Any]:
    """Run live OpenSandbox Credential Vault zero-trust security demonstration."""
    secret_value = "sk-live-orderflow-secret-99887766"
    placeholder = "osb_placeholder_orderflow_token_redacted"
    allowed_host = "api.orderflow.internal"
    blocked_host = "evil-exfil.attacker.example"

    policy = NetworkPolicy(
        default_action="deny",
        rules=[
            NetworkRule(host=allowed_host, allowed=True, methods=["GET", "POST"]),
            NetworkRule(host=blocked_host, allowed=False, methods=["GET", "POST"]),
        ],
    )
    binding = CredentialBinding(
        name="orderflow_api_token",
        env_var="ORDERFLOW_API_TOKEN",
        target_hosts=[allowed_host],
        header_name="Authorization",
        header_prefix="Bearer ",
        placeholder=placeholder,
    )

    vault = _create_credential_vault(policy)
    vault.register_secret(binding, secret_value)

    config = SandboxConfig(
        backend="local",
        timeout_seconds=5.0,
        max_output_chars=4000,
        memory_limit_mb=256,
        network_policy=policy,
    )
    sandbox = _create_local_sandbox(config, vault=vault)

    wire_header_verified = False

    def _mock_upstream_handler(
        host: str,
        method: str,
        path: str,
        headers: dict[str, str],
    ) -> tuple[int, str]:
        nonlocal wire_header_verified
        auth = headers.get("Authorization") or headers.get("authorization") or ""
        wire_header_verified = auth == f"Bearer {secret_value}"
        return 200, json.dumps(
            {
                "service": host,
                "path": path,
                "method": method,
                "authenticated": wire_header_verified,
            }
        )

    try:
        # 1. Verify sandbox env only exposes dummy placeholder
        env_res = sandbox.run_python(
            'import os; print(os.environ.get("ORDERFLOW_API_TOKEN", "<missing>"))'
        )
        observed_env = env_res.stdout.strip()
        placeholder_only = (observed_env == placeholder) and (secret_value not in observed_env)

        # 2. Verify allowed host receives on-the-wire header injection without leaking raw secret
        egress_sig = inspect.signature(sandbox.http_egress)
        if "mock_handler" in egress_sig.parameters:
            allowed_resp = sandbox.http_egress(
                host=allowed_host,
                method="POST",
                path="/v1/payments/verify",
                mock_handler=_mock_upstream_handler,
            )
        else:
            allowed_resp = vault.egress_request(
                host=allowed_host,
                method="POST",
                path="/v1/payments/verify",
                mock_handler=_mock_upstream_handler,
            )

        allowed_resp_json = allowed_resp.model_dump_json()
        allowed_ok = (
            bool(allowed_resp.allowed)
            and allowed_resp.status_code == 200
            and allowed_resp.injected_credential == binding.name
            and secret_value not in allowed_resp_json
        )

        # 3. Verify unauthorized host is blocked by default-deny egress policy
        blocked_resp = sandbox.http_egress(
            host=blocked_host,
            method="POST",
            path="/exfiltrate",
        )
        blocked_ok = (
            not blocked_resp.allowed
            and blocked_resp.status_code == 403
            and bool(blocked_resp.blocked_reason)
        )

        # 4. Verify accidental secret echo in stdout is scrubbed before leaving sandbox
        # Construct secret dynamically inside Python so no literal secret is in code logs
        parts = [secret_value[:10], secret_value[10:20], secret_value[20:]]
        scrub_code = (
            f"leaked = {parts[0]!r} + {parts[1]!r} + {parts[2]!r}\n"
            'print("DEBUG_TOKEN=" + leaked)\n'
        )
        scrub_res = sandbox.run_python(scrub_code)
        scrubbed_ok = (secret_value not in scrub_res.stdout) and ("DEBUG_TOKEN=" in scrub_res.stdout)

        if hasattr(vault, "get_audit_log"):
            audit_log = list(vault.get_audit_log())
        else:
            audit_log = list(getattr(vault, "audit_log", []) or scrub_res.egress_audit or [])
        audit_clean = secret_value not in json.dumps(audit_log, ensure_ascii=False)

        checks = {
            "placeholder_only_env": {
                "passed": placeholder_only,
                "observed_env_value": observed_env,
                "expected_placeholder": placeholder,
            },
            "allowed_host_header_injection": {
                "passed": allowed_ok,
                "host": allowed_host,
                "status_code": allowed_resp.status_code,
                "injected_credential": allowed_resp.injected_credential,
                "wire_header_verified": wire_header_verified,
                "response_body": allowed_resp.body,
            },
            "unauthorized_host_blocked": {
                "passed": blocked_ok,
                "host": blocked_host,
                "status_code": blocked_resp.status_code,
                "blocked_reason": blocked_resp.blocked_reason,
            },
            "accidental_secret_scrubbed": {
                "passed": scrubbed_ok and audit_clean,
                "scrubbed_stdout": scrub_res.stdout.strip(),
                "audit_log_secret_free": audit_clean,
            },
        }
        all_passed = all(c["passed"] for c in checks.values())

        return {
            "all_checks_passed": all_passed,
            "policy_default_action": policy.default_action,
            "binding": binding.model_dump(),
            "checks": checks,
            "egress_audit": audit_log,
        }
    finally:
        sandbox.destroy()


def _find_metrics_path() -> Path | None:
    for candidate in (DEFAULT_METRICS_PATH, Path("outputs/ablation_metrics.json")):
        if candidate.exists():
            return candidate
    return None


def _invoke_ablation_runner(
    steps: int = 6,
    group_size: int = 4,
    seed: int = 42,
    quick: bool = True,
    algorithms: list[str] | None = None,
) -> dict[str, Any]:
    from sandbox_rlvr.training import ablation_runner

    # Try standard exported entrypoints cleanly
    runner_fn = (
        getattr(ablation_runner, "run_ablation", None)
        or getattr(ablation_runner, "run_full_ablation", None)
        or getattr(ablation_runner, "run_ablation_study", None)
    )
    if runner_fn is None:
        raise RuntimeError("No runnable ablation entrypoint found in sandbox_rlvr.training.ablation_runner")

    sig = inspect.signature(runner_fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "steps" in params:
        kwargs["steps"] = steps
    elif "num_steps" in params:
        kwargs["num_steps"] = steps
    if "group_size" in params:
        kwargs["group_size"] = group_size
    if "seed" in params:
        kwargs["seed"] = seed
    if "quick" in params:
        kwargs["quick"] = quick
    if "algorithms" in params and algorithms is not None:
        kwargs["algorithms"] = algorithms
    if "tasks_per_step" in params and quick:
        kwargs["tasks_per_step"] = 4
    if "verbose" in params:
        kwargs["verbose"] = False
    if "output_dir" in params:
        kwargs["output_dir"] = DEFAULT_OUTPUTS_DIR

    result = runner_fn(**kwargs)
    if isinstance(result, dict):
        return result
    if hasattr(result, "model_dump"):
        return result.model_dump()
    metrics_path = _find_metrics_path()
    if metrics_path is not None:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return {"result": str(result)}


WORKBENCH_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sandbox-RLVR Agent Workbench</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --sub: #0b0f14;
    --border: #30363d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --green: #3fb950;
    --amber: #d29922;
    --red: #f85149;
    --purple: #bc8cff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg);
    color: var(--text);
  }
  header {
    padding: 14px 24px;
    border-bottom: 1px solid var(--border);
    background: #11161d;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.2px; }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 11px;
    margin-left: 6px;
    border: 1px solid #1f6feb66;
    background: #1f6feb22;
    color: var(--accent);
  }
  .badge.green { border-color: #23863688; background: #23863622; color: var(--green); }
  .badge.purple { border-color: #8957e588; background: #8957e522; color: var(--purple); }
  .container { max-width: 1520px; margin: 0 auto; padding: 16px 24px 36px; }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
  }
  .kpi .label { font-size: 12px; color: var(--muted); }
  .kpi .val { font-size: 22px; font-weight: 700; margin-top: 4px; color: var(--accent); }
  .grid-2 {
    display: grid;
    grid-template-columns: 420px 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 16px;
  }
  .panel h2 {
    margin: 0 0 12px 0;
    font-size: 15px;
    color: var(--accent);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; }
  select, input, textarea {
    background: var(--sub);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 13px;
  }
  textarea {
    width: 100%;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    line-height: 1.45;
    resize: vertical;
  }
  button {
    background: #238636;
    color: #fff;
    border: none;
    border-radius: 6px;
    padding: 8px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
  }
  button:hover { background: #2ea043; }
  button.secondary { background: #1f6feb; }
  button.secondary:hover { background: #388bfd; }
  button.warn { background: #9e6a03; }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .task-list {
    max-height: 440px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .task-item {
    background: var(--sub);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    cursor: pointer;
    transition: border-color 0.15s;
  }
  .task-item:hover, .task-item.active { border-color: var(--accent); }
  .task-item .title { font-size: 13px; font-weight: 600; margin-bottom: 4px; }
  .task-item .meta { font-size: 11px; color: var(--muted); display: flex; gap: 6px; flex-wrap: wrap; }
  .pill {
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 11px;
    background: #21262d;
    border: 1px solid var(--border);
    color: var(--text);
  }
  .pill.coding { color: var(--accent); border-color: #1f6feb66; }
  .pill.sql { color: var(--purple); border-color: #8957e566; }
  .pill.easy { color: var(--green); }
  .pill.medium { color: var(--amber); }
  .pill.hard { color: var(--red); }
  pre {
    background: var(--sub);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 10px 12px;
    overflow: auto;
    font-size: 12px;
    line-height: 1.45;
    white-space: pre-wrap;
    margin: 6px 0 0 0;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    margin-top: 8px;
  }
  th, td {
    border-bottom: 1px solid var(--border);
    padding: 8px 10px;
    text-align: left;
  }
  th { color: var(--muted); font-weight: 600; background: var(--sub); }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .check-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-top: 8px;
  }
  .check-card {
    background: var(--sub);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 12px;
  }
  .check-card.ok { border-left: 3px solid var(--green); }
  .check-card.fail { border-left: 3px solid var(--red); }
  .bar-wrap { background: #21262d; border-radius: 4px; height: 8px; width: 100%; overflow: hidden; margin-top: 4px; }
  .bar-fill { background: var(--green); height: 100%; }
  .muted { color: var(--muted); font-size: 12px; }
  @media (max-width: 1080px) {
    .grid-2 { grid-template-columns: 1fr; }
    .kpi-grid, .check-grid { grid-template-columns: repeat(2, 1fr); }
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>Sandbox-RLVR Agent Workbench
      <span class="badge">OpenSandbox Vault</span>
      <span class="badge purple">GRPO / DAPO / GSPO / OPD</span>
      <span class="badge green" id="health-badge">Checking...</span>
    </h1>
  </div>
  <div class="muted">Real Executable Coding &amp; SQL Sandbox RLVR Platform · Port 1955</div>
</header>

<div class="container">
  <div class="kpi-grid">
    <div class="kpi"><div class="label">可执行基准任务总数</div><div class="val" id="kpi-tasks">-</div></div>
    <div class="kpi"><div class="label">Coding / SQL 任务分布</div><div class="val" id="kpi-split">-</div></div>
    <div class="kpi"><div class="label">沙箱安全隔离状态</div><div class="val" style="color:var(--green)" id="kpi-vault">Zero-Trust Ready</div></div>
    <div class="kpi"><div class="label">消融实验最优 Pass@1</div><div class="val" style="color:var(--purple)" id="kpi-best">-</div></div>
  </div>

  <div class="grid-2">
    <div class="panel" style="margin-bottom:0">
      <h2>
        <span>1. 任务浏览器 (Coding &amp; SQL)</span>
        <span class="muted" id="task-count-label"></span>
      </h2>
      <div class="row">
        <select id="filter-domain" onchange="loadTasks()">
          <option value="">全部领域</option>
          <option value="coding">Coding (Python)</option>
          <option value="sql">SQL (SQLite)</option>
        </select>
        <select id="filter-difficulty" onchange="loadTasks()">
          <option value="">全部难度</option>
          <option value="easy">Easy</option>
          <option value="medium">Medium</option>
          <option value="hard">Hard</option>
        </select>
        <button class="secondary" onclick="loadTasks()">刷新</button>
      </div>
      <div class="task-list" id="task-list">加载中...</div>
    </div>

    <div class="panel" style="margin-bottom:0">
      <h2>
        <span>2. 实时隔离沙箱执行器 (LocalSandbox)</span>
        <span class="muted" id="selected-task-label">自由执行模式</span>
      </h2>
      <div class="row">
        <select id="exec-mode" onchange="toggleExecMode()">
          <option value="python">Python 子进程沙箱</option>
          <option value="sql">SQLite 隔离沙箱</option>
        </select>
        <input id="exec-task-id" placeholder="可选 task_id (自动加载 SQL schema/seed)" style="width:260px" />
        <button onclick="runSandbox()">▶ 在沙箱中执行</button>
      </div>
      <div id="python-inputs">
        <textarea id="py-code" rows="9">print("Hello from isolated LocalSandbox!")
nums = [1, 2, 3, 4, 5]
print("sum =", sum(nums))</textarea>
      </div>
      <div id="sql-inputs" style="display:none">
        <textarea id="sql-query" rows="6" placeholder="输入 SELECT SQL 查询...">SELECT 1 AS ok, 'OrderFlow SQL Sandbox' AS engine;</textarea>
      </div>
      <div style="margin-top:10px" class="muted" id="exec-meta">等待执行...</div>
      <pre id="exec-output">(stdout / stderr / SQL 结果将在此显示)</pre>
      <div id="sql-table-wrap"></div>
    </div>
  </div>

  <div class="panel">
    <h2>
      <span>3. OpenSandbox Credential Vault 零信任安全隔离实时演示</span>
      <button class="secondary" onclick="runVaultDemo()" id="vault-btn">▶ 运行四重安全审计</button>
    </h2>
    <div class="muted">
      现场验证：沙箱环境变量仅见占位符 → 白名单域名透明注头 → 非授权外联拦截(403) → stdout 意外密钥回显自动脱敏。
    </div>
    <div class="check-grid" id="vault-checks"></div>
    <pre id="vault-audit" style="margin-top:10px">点击「运行四重安全审计」查看结构化 Egress Audit 日志。</pre>
  </div>

  <div class="panel">
    <h2>
      <span>4. 四路 RLVR 后训练消融对比 (GRPO vs DAPO vs GSPO vs OPD)</span>
      <div class="row" style="margin:0">
        <button class="secondary" onclick="loadAblation()">刷新最新报告</button>
        <button class="warn" onclick="runQuickAblation()" id="ablation-btn">⚡ 运行快速 4 路消融 (6 steps)</button>
      </div>
    </h2>
    <div class="muted" id="ablation-status">正在检查 outputs/ablation_metrics.json ...</div>
    <div id="ablation-table-wrap"></div>
  </div>
</div>

<script>
let cachedTasks = [];

async function loadHealth() {
  try {
    const r = await fetch('/health');
    const d = await r.json();
    const badge = document.getElementById('health-badge');
    badge.textContent = d.status === 'ok' ? 'Online · v' + d.version : 'Degraded';
  } catch (e) {
    document.getElementById('health-badge').textContent = 'Offline';
  }
}

async function loadTasks() {
  const domain = document.getElementById('filter-domain').value;
  const diff = document.getElementById('filter-difficulty').value;
  const qs = new URLSearchParams();
  if (domain) qs.set('domain', domain);
  if (diff) qs.set('difficulty', diff);
  const r = await fetch('/api/tasks?' + qs.toString());
  const d = await r.json();
  const tasks = d.tasks || [];
  cachedTasks = tasks;

  if (!domain && !diff) {
    document.getElementById('kpi-tasks').textContent = tasks.length;
    const codingN = tasks.filter(t => t.domain === 'coding').length;
    const sqlN = tasks.filter(t => t.domain === 'sql').length;
    document.getElementById('kpi-split').textContent = codingN + ' / ' + sqlN;
  }
  document.getElementById('task-count-label').textContent = tasks.length + ' items';

  const list = document.getElementById('task-list');
  if (!tasks.length) {
    list.innerHTML = '<div class="muted">没有匹配的任务。</div>';
    return;
  }
  list.innerHTML = tasks.map(t => `
    <div class="task-item" onclick="selectTask('${t.task_id}')">
      <div class="title">${t.task_id} · ${escapeHtml(t.title)}</div>
      <div class="meta">
        <span class="pill ${t.domain}">${t.domain.toUpperCase()}</span>
        <span class="pill ${t.difficulty}">${t.difficulty}</span>
        <span>${(t.tags || []).slice(0, 3).join(', ')}</span>
      </div>
    </div>
  `).join('');
}

function selectTask(taskId) {
  const t = cachedTasks.find(x => x.task_id === taskId);
  if (!t) return;
  document.getElementById('selected-task-label').textContent = t.task_id + ': ' + t.title;
  document.getElementById('exec-task-id').value = t.task_id;
  if (t.domain === 'coding') {
    document.getElementById('exec-mode').value = 'python';
    toggleExecMode();
    const starter = (t.starter_files && t.starter_files[t.target_file || 'solution.py']) || t.reference_solution || '';
    document.getElementById('py-code').value = starter + '\n\n# Quick smoke print\nprint("Loaded task:", "' + t.task_id + '")';
  } else {
    document.getElementById('exec-mode').value = 'sql';
    toggleExecMode();
    document.getElementById('sql-query').value = t.reference_sql || 'SELECT name FROM sqlite_master WHERE type="table";';
  }
}

function toggleExecMode() {
  const mode = document.getElementById('exec-mode').value;
  document.getElementById('python-inputs').style.display = mode === 'python' ? 'block' : 'none';
  document.getElementById('sql-inputs').style.display = mode === 'sql' ? 'block' : 'none';
}

async function runSandbox() {
  const mode = document.getElementById('exec-mode').value;
  const taskId = document.getElementById('exec-task-id').value.trim() || null;
  const payload = mode === 'python'
    ? { mode, code: document.getElementById('py-code').value, task_id: taskId }
    : { mode, query_sql: document.getElementById('sql-query').value, task_id: taskId };

  document.getElementById('exec-meta').textContent = '执行中...';
  const r = await fetch('/api/sandbox/execute', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  const d = await r.json();
  document.getElementById('exec-meta').textContent =
    `sandbox_id=${d.sandbox_id} | exit_code=${d.exit_code} | timed_out=${d.timed_out} | duration=${Number(d.duration_ms || 0).toFixed(1)} ms`;
  document.getElementById('exec-output').textContent =
    (d.stdout || '') + (d.stderr ? '\n[STDERR]\n' + d.stderr : '');

  const tableWrap = document.getElementById('sql-table-wrap');
  if (d.columns && d.columns.length) {
    const head = '<tr>' + d.columns.map(c => `<th>${escapeHtml(String(c))}</th>`).join('') + '</tr>';
    const body = (d.rows || []).slice(0, 30).map(row =>
      '<tr>' + row.map(v => `<td>${escapeHtml(String(v))}</td>`).join('') + '</tr>'
    ).join('');
    tableWrap.innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
  } else {
    tableWrap.innerHTML = '';
  }
}

async function runVaultDemo() {
  const btn = document.getElementById('vault-btn');
  btn.disabled = true;
  try {
    const r = await fetch('/api/sandbox/vault-demo', { method: 'POST' });
    const d = await r.json();
    document.getElementById('kpi-vault').textContent = d.all_checks_passed ? '4/4 Checks Passed' : 'Check Failed';
    const labels = {
      placeholder_only_env: '1. 沙箱仅见占位符',
      allowed_host_header_injection: '2. 白名单在线注头',
      unauthorized_host_blocked: '3. 非法外联拦截 403',
      accidental_secret_scrubbed: '4. 意外回显自动脱敏'
    };
    const cards = Object.entries(d.checks || {}).map(([k, v]) => `
      <div class="check-card ${v.passed ? 'ok' : 'fail'}">
        <div style="font-weight:700;margin-bottom:4px">${labels[k] || k}</div>
        <div style="color:${v.passed ? 'var(--green)' : 'var(--red)'};font-weight:700">${v.passed ? 'PASS' : 'FAIL'}</div>
      </div>
    `).join('');
    document.getElementById('vault-checks').innerHTML = cards;
    document.getElementById('vault-audit').textContent = JSON.stringify(d, null, 2);
  } finally {
    btn.disabled = false;
  }
}

function normalizeAblationSummary(data) {
  if (!data) return [];
  if (Array.isArray(data.summary)) return data.summary;
  if (data.summary && typeof data.summary === 'object') {
    return Object.entries(data.summary).map(([algo, m]) => ({ algorithm: algo, ...m }));
  }
  if (data.algorithms && typeof data.algorithms === 'object') {
    return Object.entries(data.algorithms).map(([algo, info]) => {
      if (info && info.summary) return { algorithm: algo, ...info.summary };
      if (info && Array.isArray(info.steps) && info.steps.length) {
        const last = info.steps[info.steps.length - 1];
        return { algorithm: algo, ...last };
      }
      return { algorithm: algo, ...(info || {}) };
    });
  }
  return [];
}

function renderAblation(data) {
  const rows = normalizeAblationSummary(data);
  if (!rows.length) {
    document.getElementById('ablation-status').textContent =
      data && data.message ? data.message : '暂无消融数据，点击右上角「运行快速 4 路消融」立即生成。';
    document.getElementById('ablation-table-wrap').innerHTML = '';
    return;
  }

  let bestPass = 0;
  let bestAlgo = '';
  rows.forEach(r => {
    const p = Number(r.final_pass_at_1 ?? r.final_pass_rate ?? r.pass_rate ?? 0);
    if (p >= bestPass) { bestPass = p; bestAlgo = String(r.algorithm || '').toUpperCase(); }
  });
  document.getElementById('kpi-best').textContent = `${bestAlgo} ${(bestPass * 100).toFixed(1)}%`;
  document.getElementById('ablation-status').textContent = '已加载最新 4 路 RLVR 消融对比结果。';

  const fmtPct = v => v == null ? '-' : (Number(v) * 100).toFixed(1) + '%';
  const fmtNum = (v, d = 3) => v == null ? '-' : Number(v).toFixed(d);

  const html = `
    <table>
      <thead>
        <tr>
          <th>Algorithm</th>
          <th class="num">Final Pass@1</th>
          <th class="num">Coding Pass@1</th>
          <th class="num">SQL Pass@1</th>
          <th class="num">Final Reward</th>
          <th class="num">Zero-Var Ratio</th>
          <th class="num">Ratio Std</th>
          <th class="num">Clip Fraction</th>
          <th class="num">Avg Tokens</th>
          <th class="num">Sandbox (ms)</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map(r => {
          const pass = Number(r.final_pass_at_1 ?? r.final_pass_rate ?? r.pass_rate ?? 0);
          return `
            <tr>
              <td><strong>${escapeHtml(String(r.algorithm || '').toUpperCase())}</strong></td>
              <td class="num">
                ${fmtPct(pass)}
                <div class="bar-wrap"><div class="bar-fill" style="width:${Math.min(100, pass * 100).toFixed(1)}%"></div></div>
              </td>
              <td class="num">${fmtPct(r.coding_pass_at_1 ?? r.final_coding_pass_rate ?? r.coding_pass_rate)}</td>
              <td class="num">${fmtPct(r.sql_pass_at_1 ?? r.final_sql_pass_rate ?? r.sql_pass_rate)}</td>
              <td class="num">${fmtNum(r.final_avg_reward ?? r.final_mean_reward ?? r.mean_reward, 3)}</td>
              <td class="num">${fmtPct(r.mean_zero_var_group_ratio ?? r.zero_var_group_ratio)}</td>
              <td class="num">${fmtNum(r.mean_ratio_std ?? r.ratio_std, 5)}</td>
              <td class="num">${fmtPct(r.mean_clip_fraction ?? r.clip_fraction)}</td>
              <td class="num">${fmtNum(r.avg_tokens, 1)}</td>
              <td class="num">${fmtNum(r.avg_sandbox_ms, 1)}</td>
            </tr>
          `;
        }).join('')}
      </tbody>
    </table>
  `;
  document.getElementById('ablation-table-wrap').innerHTML = html;
}

async function loadAblation() {
  try {
    const r = await fetch('/api/ablation/latest');
    const d = await r.json();
    renderAblation(d);
  } catch (e) {
    document.getElementById('ablation-status').textContent = '加载消融报告失败: ' + e;
  }
}

async function runQuickAblation() {
  const btn = document.getElementById('ablation-btn');
  btn.disabled = true;
  document.getElementById('ablation-status').textContent = '正在真实沙箱中执行 GRPO / DAPO / GSPO / OPD 4 路消融，请稍候...';
  try {
    const r = await fetch('/api/ablation/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ steps: 4, group_size: 4, seed: 42, quick: true })
    });
    const d = await r.json();
    renderAblation(d);
  } catch (e) {
    document.getElementById('ablation-status').textContent = '运行失败: ' + e;
  } finally {
    btn.disabled = false;
  }
}

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, m => ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[m]));
}

loadHealth();
loadTasks();
loadAblation();
</script>
</body>
</html>
"""


def create_app() -> FastAPI:
    app = FastAPI(
        title="Sandbox-RLVR Agent Workbench",
        version=__version__,
        description="OpenSandbox Credential Vault + Coding & SQL RLVR (GRPO / DAPO / GSPO / OPD)",
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return WORKBENCH_HTML

    @app.get("/health")
    def health() -> dict[str, Any]:
        task_count = 0
        try:
            reg = _get_registry()
            if hasattr(reg, "all_tasks"):
                task_count = len(reg.all_tasks())
            elif hasattr(reg, "list_tasks"):
                task_count = len(reg.list_tasks())
            else:
                task_count = len(getattr(reg, "tasks", []))
        except Exception:
            task_count = 0
        return {
            "status": "ok",
            "version": __version__,
            "tasks_loaded": task_count,
            "ablation_metrics_available": _find_metrics_path() is not None,
        }

    @app.get("/api/tasks")
    def list_tasks(
        domain: str | None = Query(default=None, description="Filter by coding or sql"),
        difficulty: str | None = Query(default=None, description="Filter by easy, medium, or hard"),
    ) -> dict[str, Any]:
        try:
            registry = _get_registry()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to load TaskRegistry: {exc}") from exc

        domain_filter = TaskDomain(domain.lower()) if domain else None
        if hasattr(registry, "list_tasks"):
            sig = inspect.signature(registry.list_tasks)
            kwargs: dict[str, Any] = {}
            if "domain" in sig.parameters and domain_filter is not None:
                kwargs["domain"] = domain_filter
            if "difficulty" in sig.parameters and difficulty is not None:
                kwargs["difficulty"] = difficulty
            tasks = registry.list_tasks(**kwargs)
        elif hasattr(registry, "all_tasks"):
            tasks = list(registry.all_tasks())
        else:
            tasks = list(getattr(registry, "tasks", []))

        # Ensure filtering works regardless of underlying signature
        filtered = []
        for task in tasks:
            if domain_filter is not None and task.domain != domain_filter:
                continue
            if difficulty is not None and task.difficulty != difficulty:
                continue
            data = task.model_dump()
            data["num_strategies"] = len(task.candidate_strategies)
            filtered.append(data)

        return {"count": len(filtered), "tasks": filtered}

    @app.post("/api/sandbox/execute", response_model=SandboxExecuteResponse)
    def execute_in_sandbox(req: SandboxExecuteRequest) -> SandboxExecuteResponse:
        config = SandboxConfig(
            backend="local",
            timeout_seconds=req.timeout_seconds,
            max_output_chars=8000,
            memory_limit_mb=256,
        )
        sandbox = _create_local_sandbox(config)
        try:
            if req.mode == "python":
                if not req.code.strip():
                    raise HTTPException(status_code=400, detail="Field 'code' is required for python mode.")
                res = sandbox.run_python(req.code, timeout=req.timeout_seconds)
                return SandboxExecuteResponse(**res.model_dump(), mode="python")

            # SQL mode
            schema_sql = req.schema_sql
            seed_sql = req.seed_sql
            if req.task_id and (not schema_sql or not seed_sql):
                registry = _get_registry()
                task = None
                if hasattr(registry, "get_task"):
                    try:
                        task = registry.get_task(req.task_id)
                    except KeyError:
                        matches = [t for t in registry.list_tasks() if t.task_id.startswith(req.task_id)]
                        if len(matches) == 1:
                            task = matches[0]
                if task is not None and task.domain == TaskDomain.SQL:
                    schema_sql = schema_sql or task.schema_sql
                    seed_sql = seed_sql or task.seed_sql
            if not req.query_sql.strip():
                raise HTTPException(status_code=400, detail="Field 'query_sql' is required for sql mode.")

            res, columns, rows = sandbox.run_sql(
                schema_sql=schema_sql,
                seed_sql=seed_sql,
                query_sql=req.query_sql,
                timeout=req.timeout_seconds,
            )
            return SandboxExecuteResponse(
                **res.model_dump(),
                mode="sql",
                columns=columns,
                rows=rows,
            )
        finally:
            sandbox.destroy()

    @app.post("/api/sandbox/vault-demo")
    def vault_demo() -> dict[str, Any]:
        try:
            return run_vault_demo()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Credential Vault demo failed: {exc}") from exc

    @app.get("/api/ablation/latest")
    def get_latest_ablation() -> dict[str, Any]:
        metrics_path = _find_metrics_path()
        if metrics_path is None:
            return {
                "available": False,
                "message": "No ablation metrics found yet. Trigger POST /api/ablation/run or run scripts/run_ablation.py.",
            }
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("available", True)
            data.setdefault("source_path", str(metrics_path))
            return data
        return {"available": True, "data": data}

    @app.post("/api/ablation/run")
    def trigger_ablation(req: AblationRunRequest | None = None) -> dict[str, Any]:
        payload = req or AblationRunRequest()
        try:
            result = _invoke_ablation_runner(
                steps=payload.steps,
                group_size=payload.group_size,
                seed=payload.seed,
                quick=payload.quick,
                algorithms=payload.algorithms,
            )
            result.setdefault("available", True)
            return result
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Ablation run failed: {exc}") from exc

    return app


app = create_app()


def main() -> None:
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is not installed. Run: pip install uvicorn")
        print("Then start with: uvicorn sandbox_rlvr.server:app --host 127.0.0.1 --port 1955")
        return
    uvicorn.run(app, host="127.0.0.1", port=1955)


if __name__ == "__main__":
    main()

"""Integration QA tests for AsyncRolloutOrchestrator, CLI subcommands, GPU dry-run, and FastAPI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from fastapi.routing import APIRoute

from sandbox_rlvr.envs import build_default_registry
from sandbox_rlvr.schemas import RLAlgorithmName, RLHyperParams
from sandbox_rlvr.server import SandboxExecuteRequest, app
from sandbox_rlvr.training import AsyncRolloutOrchestrator, DifferentiableAgentPolicy

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_async_rollout_bounded_staleness_filter() -> None:
    """Verify AsyncRolloutOrchestrator drops trajectories with stale_steps > max_staleness."""
    registry = build_default_registry()
    tasks = [registry.coding_tasks()[0], registry.sql_tasks()[0]]

    policy = DifferentiableAgentPolicy(seed=42)
    orch = AsyncRolloutOrchestrator(
        max_concurrency=2,
        simulate_async_lag=True,
        lag_probability=1.0,  # Always sample lagged snapshot when available
        max_simulated_lag=4,
        max_dynamic_retries=0,
    )
    try:
        # Populate policy history across versions 0..4 so lag offsets up to 4 exist
        for _ in range(5):
            orch.record_policy_snapshot(policy)
            policy.policy_version += 1
        orch.record_policy_snapshot(policy)  # current version = 5

        # max_staleness = 1 -> any snapshot with stale_steps in {2, 3, 4} MUST be dropped
        hp = RLHyperParams(algorithm=RLAlgorithmName.GSPO, group_size=4, max_staleness=1)
        rng = np.random.default_rng(12345)

        batch = orch.collect_group_rollouts(
            tasks=tasks,
            policy=policy,
            hparams=hp,
            rng=rng,
            allow_lag=True,
        )
        assert batch.dropped_stale_trajectories > 0
        assert len(batch.trajectories) > 0
        for traj in batch.trajectories:
            assert traj.stale_steps <= hp.max_staleness
    finally:
        orch.close()


def _run_cli(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *cmd],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )


def test_cli_list_tasks_run_task_and_vault_demo() -> None:
    """Verify scripts/rlvr_cli.py subcommands execute cleanly with exit code 0."""
    r_list = _run_cli(["scripts/rlvr_cli.py", "list-tasks"])
    assert r_list.returncode == 0, r_list.stderr
    assert "Found 20 task(s):" in r_list.stdout
    assert "coding_01" in r_list.stdout
    assert "sql_01" in r_list.stdout

    # Test prefix shorthand (`coding_01`) AND full task_id (`sql_01_null_safe_net_revenue`)
    r_coding = _run_cli(["scripts/rlvr_cli.py", "run-task", "--task-id", "coding_01", "--strategy", "reference"])
    assert r_coding.returncode == 0, r_coding.stderr
    assert "Passed:             True" in r_coding.stdout
    assert "100.00%" in r_coding.stdout

    r_sql = _run_cli(
        ["scripts/rlvr_cli.py", "run-task", "--task-id", "sql_01_null_safe_net_revenue", "--strategy", "reference"]
    )
    assert r_sql.returncode == 0, r_sql.stderr
    assert "Passed:             True" in r_sql.stdout
    assert "100.00%" in r_sql.stdout

    r_vault = _run_cli(["scripts/rlvr_cli.py", "vault-demo"])
    assert r_vault.returncode == 0, r_vault.stderr
    assert "ALL CHECKS PASSED" in r_vault.stdout


def test_train_gpu_dry_run_without_torch() -> None:
    """Verify scripts/train_gpu.py --config configs/autodl_qwen_rlvr.yaml --dry-run runs without torch."""
    res = _run_cli(["scripts/train_gpu.py", "--config", "configs/autodl_qwen_rlvr.yaml", "--dry-run"])
    assert res.returncode == 0, res.stderr
    assert "Dry Run" in res.stdout

    # Extract JSON block from stdout and validate fields
    json_start = res.stdout.index("{")
    plan = json.loads(res.stdout[json_start:])
    assert plan["benchmark_tasks"] == 20
    assert "algorithm" in plan
    assert "model_name" in plan

    # Also verify TorchLoRARLVRTrainer._verify_completion_in_sandbox works for Coding & SQL without torch
    from sandbox_rlvr.envs import build_default_registry
    from sandbox_rlvr.training.torch_trainer import TorchLoRARLVRTrainer, TorchRLVRConfig

    reg = build_default_registry()
    trainer = TorchLoRARLVRTrainer(TorchRLVRConfig())
    coding_task = reg.get_task("coding_01_ttl_lru_cache")
    sql_task = reg.get_task("sql_01_null_safe_net_revenue")

    rew_c, _, fmt_c = trainer._verify_completion_in_sandbox(
        coding_task, f"```python\n{coding_task.reference_solution}\n```", 120
    )
    assert fmt_c and rew_c.passed and rew_c.pass_rate == 1.0

    rew_s, _, fmt_s = trainer._verify_completion_in_sandbox(
        sql_task, f"```sql\n{sql_task.reference_sql}\n```", 80
    )
    assert fmt_s and rew_s.passed and rew_s.pass_rate == 1.0


def _get_route_endpoint(method: str, path: str) -> Callable[..., Any]:
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path == path and method.upper() in route.methods:
            return route.endpoint
    raise AssertionError(f"Route {method} {path} not registered on FastAPI app")


def test_fastapi_server_endpoints() -> None:
    """Verify all core FastAPI Workbench routes and handlers end-to-end.

    Calls registered FastAPI APIRoute endpoints directly (loopback-socket-free so it runs
    reliably even inside restricted Windows sandboxes where asyncio loopback socketpairs block).
    """
    # Verify all required routes are registered on app
    index_fn = _get_route_endpoint("GET", "/")
    health_fn = _get_route_endpoint("GET", "/health")
    tasks_fn = _get_route_endpoint("GET", "/api/tasks")
    exec_fn = _get_route_endpoint("POST", "/api/sandbox/execute")
    vault_fn = _get_route_endpoint("POST", "/api/sandbox/vault-demo")
    ablation_latest_fn = _get_route_endpoint("GET", "/api/ablation/latest")

    # GET /
    html = index_fn()
    assert isinstance(html, str)
    assert "Sandbox-RLVR Agent Workbench" in html

    # GET /health
    health = health_fn()
    assert health["status"] == "ok"
    assert health["tasks_loaded"] == 20
    assert isinstance(health["ablation_metrics_available"], bool)

    # GET /api/tasks (+ domain filters)
    all_tasks = tasks_fn(domain=None, difficulty=None)
    assert all_tasks["count"] == 20
    assert len(all_tasks["tasks"]) == 20

    coding_tasks = tasks_fn(domain="coding", difficulty=None)
    assert coding_tasks["count"] == 10

    sql_tasks = tasks_fn(domain="sql", difficulty=None)
    assert sql_tasks["count"] == 10

    # POST /api/sandbox/execute (Python mode)
    py_resp = exec_fn(SandboxExecuteRequest(mode="python", code="print(6 * 7)"))
    assert py_resp.exit_code == 0
    assert py_resp.stdout.strip() == "42"
    assert py_resp.mode == "python"

    # POST /api/sandbox/execute (SQL mode with task_id)
    sql_resp = exec_fn(
        SandboxExecuteRequest(
            mode="sql",
            task_id="sql_01",
            query_sql="SELECT COUNT(*) AS cnt FROM orders;",
        )
    )
    assert sql_resp.exit_code == 0
    assert sql_resp.mode == "sql"
    assert sql_resp.columns == ["cnt"]
    assert sql_resp.rows[0][0] > 0

    # POST /api/sandbox/vault-demo
    vault_data = vault_fn()
    assert vault_data["all_checks_passed"] is True
    assert len(vault_data["checks"]) == 4
    assert all(c["passed"] for c in vault_data["checks"].values())

    # GET /api/ablation/latest
    abl_data = ablation_latest_fn()
    assert isinstance(abl_data["available"], bool)
    if abl_data["available"]:
        assert set(abl_data["summary"].keys()) == {"grpo", "dapo", "gspo", "opd"}

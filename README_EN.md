<div align="center">

# 🧪 Sandbox-RLVR Agent

### *End-to-End Sandbox-Verified Coding & SQL Agentic RL (RLVR) Platform*

[简体中文](README.md) | **English**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Algorithms](https://img.shields.io/badge/RLVR-GRPO%20%7C%20DAPO%20%7C%20GSPO%20%7C%20OPD-orange?style=flat-square)](src/sandbox_rlvr/algorithms/)
[![OpenSandbox](https://img.shields.io/badge/Security-OpenSandbox%20Credential%20Vault-1f6feb?style=flat-square)](src/sandbox_rlvr/sandbox/)
[![Tests](https://img.shields.io/badge/Tests-19%2F19%20Passed-2ea44f?style=flat-square)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[Overview](#-1-overview) · [Architecture](#-2-architecture--modules) · [Algorithms](#-3-rlvr-algorithm-comparison) · [Benchmarks](#-4-verified-4-way-ablation-results) · [Quick Start](#-5-quick-start) · [Structure](#-6-repository-structure)

</div>

---

> **Sandbox-RLVR Agent combines Alibaba `OpenSandbox`-style 3-plane isolation & Credential Vault, `SkyRL / AReaL` async bounded-staleness rollout, `OpenPipe ART` multi-turn verifiable coding/SQL environments, and exact implementations of `Vanilla GRPO`, `ByteDance DAPO`, `Qwen GSPO`, and `Thinking Machines OPD` (On-Policy Distillation).**

---

## 1. Overview

Post-training coding and SQL agents via Reinforcement Learning with Verifiable Rewards (RLVR) faces three core engineering and algorithmic challenges:
1. **Execution Security & Secret Leakage**: Running untrusted model-generated Python/SQL directly on a host risks infinite loops, SQLite privilege escalation (`ATTACH` / `LOAD_EXTENSION`), and environment-variable credential exfiltration.
2. **Zero-Variance Groups & Length/Ratio Instability**: Token-level importance ratios in Vanilla GRPO suffer from variance explosion on long multi-turn sequences, while all-pass/all-fail groups collapse advantages to zero.
3. **Sparse Outcome Supervision**: Terminal 0/1 pass signals converge slowly on multi-step engineering tasks without dense per-token feedback.

`sandbox-rlvr-agent` solves these in a unified stack that runs **100% locally on CPU (zero GPU/Docker required)** and scales cleanly to **AutoDL CUDA GPUs (`Qwen2.5-Coder` + PEFT LoRA)**:
- **OpenSandbox 3-Plane Isolation & Credential Vault**: Placeholder-only sandbox env vars, default-deny `NetworkPolicy` egress proxy, on-the-wire header injection, and automatic stdout/stderr secret scrubbing.
- **20 Executable Engineering Tasks**: 10 Python systems/algorithm bugfix tasks (with public + hidden unit test suites) and 10 OrderFlow fintech/e-commerce multi-table SQLite analytical tasks.
- **4 Exact RLVR Algorithms**: Unified NumPy differentiable & OOM-safe PyTorch/LoRA implementations of **GRPO**, **DAPO**, **GSPO**, and **OPD**.

---

## 2. Architecture & Modules

```mermaid
flowchart LR
    T["20 Coding & SQL Tasks"] --> O["AsyncRolloutOrchestrator<br/>(policy_version + max_staleness)"]
    O --> P["SandboxPool (Concurrency Guard)"]
    P --> S["LocalSandbox / OpenSandbox<br/>Python Subprocess + SQLite Guard"]
    V["CredentialVault<br/>Placeholders + Egress Proxy + Scrubber"] -.-> S
    S --> VER["CodeVerifier / SQLVerifier<br/>Hidden Tests + Exact Row/Col Match"]
    VER --> R["Composite RewardBreakdown<br/>(Outcome + Format + Overlong + Security)"]
    R --> ALGO["RLVR Loss Dispatcher<br/>GRPO / DAPO / GSPO / OPD"]
    ALGO --> POL["Differentiable NumPy Policy /<br/>PyTorch + PEFT LoRA Trainer"]
    POL --> O
```

| Module | Path | Responsibilities |
|---|---|---|
| **Sandbox & Credential Vault** | `src/sandbox_rlvr/sandbox/` | `BaseSandbox` lifecycle (`create/pause/resume/destroy`), isolated `LocalSandbox` (Windows/Linux UTF-8 subprocess timeout, SQLite guard), `CredentialVault` zero-trust proxy, `SandboxPool`, and lazy `opensandbox` SDK adapter |
| **Executable Environments & Verifiers** | `data/`, `src/sandbox_rlvr/envs/` | 20 executable tasks + 5 strategy tiers each, `CodingSandboxEnv` & `SQLSandboxEnv` Step-level MDPs, `CodeVerifier` & `SQLVerifier`, DAPO overlong shaping & security penalties |
| **RLVR Algorithms** | `src/sandbox_rlvr/algorithms/` | Exact math kernels for `grpo.py`, `dapo.py` (Clip-Higher + Dynamic Sampling + Token-Level Loss + Overlong), `gspo.py` (length-normalized geometric-mean sequence ratio), and `opd.py` (token-level negative reverse KL) |
| **Async Rollout & Trainers** | `src/sandbox_rlvr/training/` | `AsyncRolloutOrchestrator` with bounded staleness filtering (`stale_steps > max_staleness`), local `DifferentiableAgentPolicy` ablation engine, and OOM-safe `TorchLoRARLVRTrainer` (fused `-F.cross_entropy`) |
| **CLI & FastAPI Workbench** | `src/sandbox_rlvr/server.py`, `scripts/` | Port `1955` web workbench + REST API, unified CLI (`list-tasks`, `run-task`, `vault-demo`, `ablation`, `serve`), and AutoDL GPU runner |

---

## 3. RLVR Algorithm Comparison

Full mathematical derivations and sequence diagrams are in [docs/architecture.md](docs/architecture.md).

| Dimension | **Vanilla GRPO** | **ByteDance DAPO** | **Qwen GSPO** | **Thinking Machines OPD** |
|---|---|---|---|---|
| **Importance Ratio** | Token-level $r_{i,t}$ | Token-level $r_{i,t}$ | **Sequence geometric mean** $s_i = \exp(\frac{1}{\|y_i\|}\sum_t \log r_{i,t})$ | On-policy reverse KL |
| **Clipping** | Symmetric $[1-\epsilon, 1+\epsilon]$ | **Clip-Higher** $[1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}]$ | **Sequence clip** $[1-\epsilon_{\text{gspo}}, 1+\epsilon_{\text{gspo}}]$ | Dense token-level policy gradient |
| **Zero-Var Groups** | Kept (zero gradient) | **Dynamic Sampling** filter & resample | Optional dynamic filter | Naturally active via per-token teacher KL |
| **Length & Regularization** | Schulman $k_3$ KL | **Overlong Reward Shaping** + Token-level loss | Length-normalized sequence ratio | $A_t = \log\pi_{\text{teacher}} - \log\pi_\theta$ + outcome blend |

---

## 4. Verified 4-Way Ablation Results

### 4.1 Local CPU Real-Sandbox 4-Way Ablation (24 Steps, 20 Tasks)

Run `python scripts/run_ablation.py --config configs/local_ablation.yaml` (full report in [`results/ablation_report.md`](results/ablation_report.md)):

| Algorithm | Init Pass@1 | Step 3 Pass@1 | Final Pass@1 | Active Group Ratio | Zero-Var Ratio | Train Avg Tokens | Ratio Std | Clip Fraction | Dropped Stale | Sandbox Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Vanilla GRPO** | 0.0% | 37.5% | **100.0%** | 22.4% | 77.6% | 230.0 | 0.0841 | 2.1% | 69 | 125.9 ms |
| **ByteDance DAPO** | 0.0% | 34.4% | **100.0%** | **32.3%** | **67.7%** | **179.0** | 0.0969 | 4.3% | 69 | 126.9 ms |
| **Qwen GSPO** | 0.0% | 37.5% | **100.0%** | **32.3%** | **67.7%** | **182.4** | 0.1182 | 10.4% | 69 | 126.5 ms |
| **Thinking Machines OPD** | 0.0% | **71.9%** | **100.0%** | **100.0%** | 73.4% | **177.9** | 0.1007 | 3.2% | 69 | 126.4 ms |

### 4.2 Real `Qwen2.5-Coder` GPU Verification (AutoDL `1× NVIDIA A800-SXM4-80GB`)

Executed `bash scripts/run_gpu_ablation.sh` (`Student: Qwen2.5-Coder-1.5B-Instruct` LoRA `r=16`, `OPD Teacher: Qwen2.5-Coder-7B-Instruct`, 16 steps × 4 tasks × 4 rollouts = 256 sandbox trajectories per algorithm; full artifacts in [`results/gpu_ablation_report.md`](results/gpu_ablation_report.md) and [`results/gpu_rlvr_train.log`](results/gpu_rlvr_train.log)):

| Run | Eval Pass@1 | Rollout Avg Pass% | Rollout Peak (Coding / SQL) | Mean Reward | Eval Avg Tokens | Zero-Var Ratio | Active Group Ratio | Ratio Std | Mean KL | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BASE (Zero-Shot)** | **5.0%** (1/20) | - | - | 0.229 | 235.8 | - | - | - | - | - |
| **Vanilla GRPO** | 5.0% (1/20) | 4.69% | 25.0% (0% / 100%) | **0.241** | 243.2 | 28.1% | 71.9% | 0.0151 | 0.0000 | 542.9 s |
| **ByteDance DAPO** | 5.0% (1/20) | **8.59%** | **31.2%** (0% / 75%) | 0.234 | 236.8 | **6.2%** | **93.8%** | 0.0146 | 0.0001 | 521.7 s |
| **Qwen GSPO** | 5.0% (1/20) | 5.47% | 25.0% (0% / 75%) | 0.215 | 242.1 | 15.6% | 84.4% | **0.0007** | 0.0000 | 535.0 s |
| **Thinking Machines OPD** | 5.0% (1/20) | 5.86% | **31.2% (12.5% / 75%)** | **0.240** | **233.1** | 18.8% | **100.0%** | 0.0146 | **0.1301** | 539.0 s |

**Key Takeaways:**
- **GSPO cuts importance ratio std by `21.6×`** on real Qwen2.5-Coder sequences (`0.0151 → 0.0007`).
- **DAPO dynamic sampling reduces zero-variance groups by `4.5×`** (`28.1% → 6.2%`), nearly doubling rollout pass rate (`4.69% → 8.59%`).
- **OPD with the 7B teacher** provides dense per-token KL signal (`0.1301`, `100%` active groups), achieves the shortest greedy completions (`233.1 tokens`), and is the only method to solve Python coding tasks during RLVR sampling (`12.5%`).

---

## 5. Quick Start

```bash
git clone https://github.com/weiyuansuisuipingan/sandbox-rlvr-agent.git
cd sandbox-rlvr-agent
pip install -e ".[dev]"

python data/build_datasets.py
python -m pytest -v

python scripts/rlvr_cli.py vault-demo
python scripts/rlvr_cli.py run-task --task-id coding_01 --strategy reference
python scripts/run_ablation.py
python scripts/rlvr_cli.py serve --port 1955
```

For CUDA / AutoDL training (`Qwen2.5-Coder-1.5B/7B` + LoRA), see [AUTODL_RUN_GUIDE.md](AUTODL_RUN_GUIDE.md).

---

## 6. Repository Structure

```text
sandbox-rlvr-agent/
├── .github/workflows/ci.yml
├── configs/                # local_ablation.yaml, autodl_qwen_rlvr.yaml, sandbox_security.yaml
├── data/                   # build_datasets.py + 20 Coding & SQL benchmark tasks
├── docs/architecture.md    # 3-plane sandbox, MDP, exact math & async staleness design
├── results/                # Verified local 24-step & AutoDL A800-80GB real GPU outputs
├── scripts/                # rlvr_cli.py, run_ablation.py, train_gpu.py, run_gpu_ablation.sh
├── src/sandbox_rlvr/       # schemas, sandbox/, envs/, algorithms/, training/, server.py
├── tests/                  # 19/19 passing unit & integration tests
├── AUTODL_RUN_GUIDE.md
├── LICENSE                 # MIT
├── requirements.txt
└── pyproject.toml
```

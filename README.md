<div align="center">

# 🧪 Sandbox-RLVR Agent

### *面向真实隔离沙箱的 Coding & SQL 多轮 Agentic RL（RLVR）端到端工程与算法平台*

**简体中文** | [English](README_EN.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Algorithms](https://img.shields.io/badge/RLVR-GRPO%20%7C%20DAPO%20%7C%20GSPO%20%7C%20OPD-orange?style=flat-square)](src/sandbox_rlvr/algorithms/)
[![OpenSandbox](https://img.shields.io/badge/Security-OpenSandbox%20Credential%20Vault-1f6feb?style=flat-square)](src/sandbox_rlvr/sandbox/)
[![Tests](https://img.shields.io/badge/Tests-19%2F19%20Passed-2ea44f?style=flat-square)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[核心定位](#-1-项目定位与工程背景) · [架构设计](#-2-系统架构与模块对照) · [算法对比](#-3-四路-rlvr-算法核心机制对比) · [实测数据](#-4-实测-4-路消融实验结果20-道真实可执行-coding--sql-任务) · [快速开始](#-5-快速开始) · [目录结构](#-6-目录结构)

</div>

---

> **Sandbox-RLVR Agent = Alibaba `OpenSandbox` 三平面安全沙箱与 Credential Vault + `SkyRL / AReaL` 异步有界陈旧度 Rollout + `OpenPipe ART` 多轮任务轨迹评测 + `GRPO / DAPO / GSPO / OPD` 四路精确后训练内核**

| 🔒 **OpenSandbox 零信任凭证** | 📉 **GSPO 方差压缩 21.6×** | ⚡ **OPD Step 3 飙升至 71.9%** |
| :---: | :---: | :---: |
| 沙箱内仅见占位符、出站白名单在线注头、stdout/stderr 泄露自动脱敏 | 序列级长度归一化几何平均比率在真实 `Qwen2.5-Coder` 上将 `Ratio Std` 压至 `0.0007` | 逐 Token 反向 KL 教师引导实现 `100%` 活跃组利用率，并在 Coding 采样阶段率先破零 |

---

## 1. 项目定位与工程背景

### 为什么需要 Sandbox-Verified Agentic RL（RLVR）？
传统大模型后训练（SFT / 基于主观打分模型的 RLHF）在 Coding 与 SQL 等真实工程 Agent 场景下面临三大核心瓶颈：
1. **静态 SFT 存在严重的 Exposure Bias**：离线拟合专家轨迹无法让模型学会“写错代码 → 看测试报错 → 定点修复 → 再次验证”的真实多轮闭环；
2. **RL 执行安全与凭证泄漏风险**：让探索期策略在宿主机直接执行 Python/SQL 极易引发死循环、SQLite 越权、环境变量密钥泄漏；
3. **长多轮轨迹上的算法稳定性与样本效率权衡**：Vanilla GRPO 在多轮 Agent 场景中频繁遭遇**零方差组退化**、**Token 级重要性采样方差爆炸**、**输出长度失控**以及**稀疏 0/1 结果奖励收敛慢**等核心痛点。

本项目融合 2025–2026 Agentic RL 领域五大代表性开源/前沿范式，构建了一套**本地 CPU 零依赖可完整运行 + AutoDL GPU（1× A800-80GB / 2× 4090D）LoRA 一键上卡**的统一工程与算法实验平台：
- **`alibaba/OpenSandbox`**：三平面沙箱隔离协议（`BaseSandbox`）、默认拒绝出站策略（`NetworkPolicy`）与 **Credential Vault**（沙箱仅见占位符、出站代理在线注头、输出自动脱敏）；
- **`NovaSky-AI/SkyRL` & `AReaL`**：异步并发沙箱池（`SandboxPool`）、策略版本号追踪与**有界陈旧度（Bounded Staleness）**离策略过滤；
- **`OpenPipe/ART`**：面向真实多轮工具交互（`INSPECT / EDIT_FILE / RUN_TESTS / RUN_SQL / SUBMIT`）的 Step-level MDP 环境与确定性 Verifier；
- **`ByteDance DAPO` & `Qwen GSPO`**：完整复现 Clip-Higher、Dynamic Sampling、Token-Level Loss、Overlong Reward Shaping 与序列级长度归一化几何平均比率 $s_i(\theta)$；
- **`Thinking Machines OPD`（On-Policy Distillation）**：学生策略在真实沙箱中 On-Policy 采样、教师策略提供逐 Token 反向 KL 密集优势并与 RLVR 结果奖励融合。

---

## 2. 系统架构与模块对照

```mermaid
flowchart LR
    T["20 道 Coding / SQL 任务"] --> O["AsyncRolloutOrchestrator<br/>(policy_version + max_staleness)"]
    O --> P["SandboxPool (并发控制)"]
    P --> S["LocalSandbox / OpenSandbox<br/>Python 子进程 + SQLite 守卫"]
    V["CredentialVault<br/>占位符注入 + Egress 代理 + 输出脱敏"] -.-> S
    S --> VER["CodeVerifier / SQLVerifier<br/>隐藏单测 + 精确结果集比对"]
    VER --> R["复合 RewardBreakdown<br/>(Outcome + Format + Overlong + Security)"]
    R --> ALGO["RLVR 算法调度内核<br/>GRPO / DAPO / GSPO / OPD"]
    ALGO --> POL["本地可微 NumPy 策略 /<br/>PyTorch + PEFT LoRA Trainer"]
    POL --> O
```

| 业界参考范式 | 本项目核心模块 | 核心工程职责 |
|---|---|---|
| **OpenSandbox Runtime & Credential Vault** | `src/sandbox_rlvr/sandbox/` (`protocol.py`, `credential_vault.py`, `local_sandbox.py`, `opensandbox_adapter.py`, `pool.py`) | 统一 `BaseSandbox` 生命周期协议；隔离临时目录 + 子进程超时 + SQLite 危险语句拦截；Credential Vault 占位符隔离、默认拒绝 Egress 代理、在线 Header 注入与 stdout/stderr 脱敏；可选无缝桥接官方 `opensandbox` SDK |
| **OpenPipe ART Multi-Turn Env & Verifiers** | `data/build_datasets.py`, `src/sandbox_rlvr/envs/` (`coding_env.py`, `sql_env.py`, `verifiers.py`, `registry.py`) | **20 道真实可执行工程任务**（10 道后端/算法 Python Bugfix + 10 道 OrderFlow 金融电商多表 SQL 分析）；多轮 Step-level MDP；隐藏单元测试与精确 SQL 结果集比对 Verifier + 复合 `RewardBreakdown` |
| **GRPO / DAPO / GSPO / OPD 数学内核** | `src/sandbox_rlvr/algorithms/` (`grpo.py`, `dapo.py`, `gspo.py`, `opd.py`, `losses.py`) | 四路后训练算法严格数学实现与统一调度接口 `compute_rlvr_step`，完整统计 Loss、Clip Fraction、Schulman $k_3$ KL、Ratio Std、Zero-Var Group Ratio |
| **SkyRL / AReaL Async Rollout & Trainer** | `src/sandbox_rlvr/training/` (`numpy_policy.py`, `async_rollout.py`, `ablation_runner.py`, `torch_trainer.py`) | 并发异步 Rollout 编排 + Bounded Staleness 过滤 + 动态采样重试；本地纯 NumPy 可微策略（真实跑通 4 路端到端消融）+ OOM 安全熔断熵计算 PyTorch/LoRA GPU 训练器 |
| **CLI & FastAPI Workbench** | `src/sandbox_rlvr/server.py`, `scripts/rlvr_cli.py`, `scripts/run_ablation.py`, `scripts/train_gpu.py` | 1955 端口交互式 Web 工作台（任务浏览、在线 Python/SQL 沙箱、Credential Vault 安全审计演示、四路消融仪表盘）与全功能命令行工具 |

---

## 3. 四路 RLVR 算法核心机制对比

详细数学推导与架构图见 [docs/architecture.md](docs/architecture.md)。

| 对比维度 | **Vanilla GRPO** | **ByteDance DAPO** | **Qwen GSPO** | **Thinking Machines OPD** |
|---|---|---|---|---|
| **重要性比率粒度** | Token 级 $r_{i,t} = \frac{\pi_\theta(y_{i,t})}{\pi_{\text{old}}(y_{i,t})}$ | Token 级 $r_{i,t}$ | **序列级长度归一化几何平均** $s_i = \exp(\frac{1}{|y_i|}\sum_t \log r_{i,t})$ | On-Policy 反向 KL（无需离策略高方差比率） |
| **裁剪策略** | 对称裁剪 $[1-\epsilon,\, 1+\epsilon]$ | **Clip-Higher 非对称裁剪** $[1-\epsilon_{\text{low}},\, 1+\epsilon_{\text{high}}]$ | **序列级窄半径裁剪** $[1-\epsilon_{\text{gspo}},\, 1+\epsilon_{\text{gspo}}]$ | 密集 Token 策略梯度更新 |
| **零方差组处理** | 保留（梯度退化为 0） | **Dynamic Sampling 动态过滤重采** | 可选配合动态过滤 | 天然非零（逐 Token Teacher 反向 KL 提供密集信号） |
| **Loss 归一化方式** | 样本内均值后再跨样本平均 | **全批活跃 Token 级统一平均** | 序列级均值 | 全批 Token 级均值 |
| **长度与正则控制** | Schulman $k_3$ KL 惩罚 | **Overlong Reward Shaping** 软长度惩罚 | 序列级比率天然抑制长序列方差爆炸 | **逐 Token Reverse KL** $A_t = \log\pi_{\text{teacher}} - \log\pi_\theta$ + 结果奖励融合 |
| **典型工程优势** | 实现简洁、经典基线 | 解决熵坍缩与冗余长链 | 多轮/MoE/异步陈旧轨迹下最稳健 | 样本效率最高、收敛步数最少 |

---

## 4. 实测 4 路消融实验结果（20 道真实可执行 Coding & SQL 任务）

### 4.1 本地纯 CPU 真实沙箱 4 路消融（24 Steps）

运行 `python scripts/run_ablation.py --config configs/local_ablation.yaml`（`steps=24, tasks_per_step=8, group_size=4, seed=42`，在全部 10 道 Python Coding + 10 道 OrderFlow SQL 真实隔离沙箱任务上完成实测，归档报告见 [`results/ablation_report.md`](results/ablation_report.md) 与 [`results/ablation_metrics.json`](results/ablation_metrics.json)）：

| 算法 | Init Pass@1 | Step 3 Pass@1 | Final Pass@1 (Coding / SQL) | Final Reward | Active Group Ratio | Zero-Var Ratio | Train Avg Tokens | Ratio Std | Clip Fraction | Dropped Stale | Avg Sandbox Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Vanilla GRPO** | 0.0% | 37.5% | **100.0%** (100% / 100%) | 1.225 | 22.4% | 77.6% | 230.0 | 0.0841 | 2.1% | 69 | 125.9 ms |
| **ByteDance DAPO** | 0.0% | 34.4% | **100.0%** (100% / 100%) | 1.225 | **32.3%** | **67.7%** | **179.0** | 0.0969 | 4.3% | 69 | 126.9 ms |
| **Qwen GSPO** | 0.0% | 37.5% | **100.0%** (100% / 100%) | 1.225 | **32.3%** | **67.7%** | **182.4** | 0.1182 | 10.4% | 69 | 126.5 ms |
| **Thinking Machines OPD** | 0.0% | **71.9%** | **100.0%** (100% / 100%) | 1.225 | **100.0%** | 73.4% | **177.9** | 0.1007 | 3.2% | 69 | 126.4 ms |

**关键实测结论：**
- **OPD（On-Policy Distillation）早期收敛最快、样本利用率最高**：凭借逐 Token 反向 KL 教师引导，在 **Step 3 即飙升至 71.9%**（同期 GRPO/DAPO/GSPO 为 34.4%–37.5%），活跃组利用率达 **100.0%**（即使全对/全错零方差组依然提供有效梯度），训练期平均长度最短（**177.9 tokens**，较 GRPO 的 230.0 降低 **22.7%**）。
- **DAPO / GSPO 显著缓解零方差退化与冗长输出**：通过 Dynamic Sampling 与 Overlong Reward Shaping，零方差组占比从 GRPO 的 **77.6% 降至 67.7%**，活跃组比例提升 **+44%**（22.4% → 32.3%），训练期平均 Token 长度减少 **20.7%–22.2%**；在独立高噪声 Token 序列单测中，GSPO 序列级几何平均比率相比 Token 级 GRPO 实现了 **>5× 的比率方差压缩**。
- **异步有界陈旧度与安全沙箱验证**：全部 4 路实验均精准拦截并丢弃 **69 条** `stale_steps > max_staleness` 的陈旧离策略轨迹；全量 `python -m pytest -v` **19/19 通过（0 失败）**，Credential Vault 4 项零信任安全校验全部通过。

### 4.2 云端真实 `Qwen2.5-Coder` 实测对比（AutoDL `1× NVIDIA A800-SXM4-80GB`）

在 AutoDL 云端实例（`h6hzzysxeh-1bddf1be`，北京B区 `1× NVIDIA A800-SXM4-80GB (80GB)`，`PyTorch 2.16.0+cu132`，`transformers 5.27.1`，`peft 0.22.0`）上运行 `bash scripts/run_gpu_ablation.sh`（Student: `Qwen2.5-Coder-1.5B-Instruct` LoRA `r=16`，OPD Teacher: `Qwen2.5-Coder-7B-Instruct`，每路 `16 steps × 4 tasks × 4 rollouts = 256` 条真实沙箱轨迹，详见 [`results/gpu_ablation_report.md`](results/gpu_ablation_report.md) 与 [`results/gpu_rlvr_train.log`](results/gpu_rlvr_train.log)）：

| 算法 | Eval Pass@1 | Rollout Avg Pass% | Rollout Peak (Coding / SQL) | Mean Reward | Eval Avg Tokens | Zero-Var Ratio | Active Group Ratio | Ratio Std | Mean KL | Sandbox Latency | 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BASE (Zero-Shot)** | **5.0%** (1/20) | - | - | 0.229 | 235.8 | - | - | - | - | - | - |
| **Vanilla GRPO** | 5.0% (1/20) | 4.69% | 25.0% (0% / 100%) | **0.241** | 243.2 | 28.1% | 71.9% | 0.0151 | 0.0000 | 4.12 ms | 542.9 s |
| **ByteDance DAPO** | 5.0% (1/20) | **8.59%** | **31.2%** (0% / 75%) | 0.234 | 236.8 | **6.2%** | **93.8%** | 0.0146 | 0.0001 | 4.29 ms | 521.7 s |
| **Qwen GSPO** | 5.0% (1/20) | 5.47% | 25.0% (0% / 75%) | 0.215 | 242.1 | 15.6% | 84.4% | **0.0007** | 0.0000 | 5.63 ms | 535.0 s |
| **Thinking Machines OPD** | 5.0% (1/20) | 5.86% | **31.2% (12.5% / 75%)** | **0.240** | **233.1** | 18.8% | **100.0%** | 0.0146 | **0.1301** | 4.13 ms | 539.0 s |

**真实大模型实测洞察：**
- **GSPO 比率方差压缩 `21.6×`**：在真实 Qwen2.5-Coder 长代码/SQL 生成序列上，序列级长度归一化几何平均比率将 `Ratio Std` 从 GRPO 的 `0.0151` 压降至 **`0.0007`**，验证了长链路推理中的方差抑制效应；
- **DAPO 动态采样显著消除零方差组**：将 `Zero-Var Ratio` 从 GRPO 的 `28.1%` 降至 **`6.2%`**（活跃组利用率 `71.9% → 93.8%`），训练期采样平均通过率从 `4.69%` 提升至 **`8.59%`**（`+83%`）；
- **OPD 7B Teacher 突破稀疏奖励瓶颈**：在 `~21 GB` 峰值显存下同卡加载 `1.5B + 7B Teacher`，提供 `KL = 0.1301` 逐 Token 密集引导（活跃组 `100.0%`），在训练采样阶段成为唯一在 Python Coding 上突破 `0%` 的算法（`12.5%`），并产出最短评估长度（`233.1 tokens`）；
- **诚实局限性复盘**：在仅 `16` 步、`lr=1.5e-5` 且未做 SFT 冷启动的纯 LoRA 小预算条件下，1.5B 模型的贪心 `Eval Pass@1` 仍停留在 `5.0%`（需要先经 SFT 轨迹冷启动或扩展至 80–150 步以进一步拉高贪心解码通过率）。

---

## 5. 快速开始

本项目默认**零 GPU、零 Docker、纯本地离线可完整运行**（Windows 11 / Linux / macOS 均已适配）。

```bash
# 1. 克隆仓库并安装依赖
git clone https://github.com/weiyuansuisuipingan/sandbox-rlvr-agent.git
cd sandbox-rlvr-agent
pip install -e ".[dev]"

# 2. 生成/校验 20 道真实可执行 Coding & SQL 基准任务
python data/build_datasets.py

# 3. 运行全部单元与端到端测试（19/19 Passed）
python -m pytest -v

# 4. CLI 体验：查看任务列表、真实沙箱评测与 Credential Vault 零信任安全演示
python scripts/rlvr_cli.py list-tasks
python scripts/rlvr_cli.py run-task --task-id coding_01 --strategy reference
python scripts/rlvr_cli.py run-task --task-id sql_01 --strategy reference
python scripts/rlvr_cli.py vault-demo

# 5. 运行 4 路 RLVR 消融实验（GRPO vs DAPO vs GSPO vs OPD）
python scripts/rlvr_cli.py ablation --quick       # 快速冒烟对比
python scripts/run_ablation.py                    # 完整消融实验 -> outputs/ablation_report.md

# 6. 启动 FastAPI 交互式工作台（默认端口 1955）
python scripts/rlvr_cli.py serve --port 1955
# 浏览器打开 http://127.0.0.1:1955
```

### AutoDL GPU 上卡训练（Qwen2.5-Coder / Qwen3 + LoRA）
完整单卡（A800-80GB / RTX 4090）与双卡部署、真实 OpenSandbox Docker/K8s 对接步骤，请参见 [AUTODL_RUN_GUIDE.md](AUTODL_RUN_GUIDE.md)：

```bash
# 本地或 GPU 节点上先执行 Dry-Run 校验配置
python scripts/train_gpu.py --config configs/autodl_qwen_rlvr.yaml --dry-run

# AutoDL GPU 节点一键跑完 Base + GRPO + DAPO + GSPO + OPD
bash scripts/run_gpu_ablation.sh
```

---

## 6. 目录结构

```text
sandbox-rlvr-agent/
├── .github/workflows/ci.yml           # GitHub Actions 跨 Python 版本 CI 流水线
├── configs/
│   ├── local_ablation.yaml            # 本地 4 路 RLVR 消融超参配置
│   ├── autodl_qwen_rlvr.yaml          # AutoDL GPU Qwen + LoRA 训练配置
│   └── sandbox_security.yaml          # OpenSandbox 出站白名单与 Credential Vault 规则
├── data/
│   ├── build_datasets.py              # 20 道 Coding/SQL 基准构建与 100% 参考解自校验脚本
│   ├── coding_tasks.json              # 10 道 Python 后端/算法沙箱任务（含公测/隐测/5档策略）
│   └── sql_tasks.json                 # 10 道 OrderFlow 金融电商 SQLite 任务（含精确结果集）
├── docs/
│   └── architecture.md                # 三平面沙箱、MDP、4路算法数学推导与异步 Rollout 文档
├── results/
│   ├── ablation_metrics.json          # 本地 24-step 4 路消融逐步指标
│   ├── ablation_report.md             # 本地 24-step Markdown 消融报告
│   ├── gpu_ablation_report.md         # AutoDL A800-80GB 真实 Qwen2.5-Coder 对比报告
│   ├── gpu_rlvr_train.log             # AutoDL A800-80GB 全程训练日志
│   └── gpu_runs/                      # Base/GRPO/DAPO/GSPO/OPD 逐 Step JSONL 与评测汇总
├── scripts/
│   ├── rlvr_cli.py                    # 统一 CLI（list-tasks / run-task / vault-demo / ablation / serve）
│   ├── run_ablation.py                # 4 路本地真实沙箱消融实验入口
│   ├── train_gpu.py                   # AutoDL PyTorch + LoRA RLVR 训练入口
│   ├── run_gpu_ablation.sh            # 一键全流程云端 GPU 消融脚本
│   ├── summarize_gpu_ablation.py      # GPU 多路 eval_summary.json 汇总报告生成
│   └── package_autodl_zip.py          # 生成 Linux 兼容路径的 AutoDL 部署包
├── src/sandbox_rlvr/
│   ├── schemas.py                     # 全局共享 Pydantic 数据契约
│   ├── sandbox/                       # OpenSandbox 隔离运行时、Credential Vault、并发池与 SDK 适配
│   ├── envs/                          # Coding/SQL 多轮 Step-level MDP、Verifiers 与任务注册表
│   ├── algorithms/                    # GRPO / DAPO / GSPO / OPD 精确数学内核与统一调度器
│   ├── training/                      # 可微 NumPy 策略、异步 Rollout 编排、消融引擎与 PyTorch Trainer
│   └── server.py                      # FastAPI 1955 端口 REST API + 交互式 Web Workbench
├── tests/                             # 沙箱安全、环境评测、四路算法与 API 集成测试（19/19 Passed）
├── AUTODL_RUN_GUIDE.md                # AutoDL 部署与 OpenSandbox 实战指南
├── LICENSE                            # MIT License
├── requirements.txt                   # 核心与测试依赖
└── pyproject.toml                     # 项目元数据与可选依赖定义
```

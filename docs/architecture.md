# Sandbox-RLVR Agent — 深度架构与算法设计文档

本文档系统阐述 **`sandbox-rlvr-agent`** 的四大核心工程与算法支柱：
1. **OpenSandbox 三平面隔离架构与 Credential Vault 零信任凭证注入流**；
2. **多轮 Coding & SQL Step-level MDP 与可验证奖励（RLVR）评测器设计**；
3. **四路后训练核心算法（Vanilla GRPO / ByteDance DAPO / Qwen GSPO / Thinking Machines OPD）的严格数学对比**；
4. **SkyRL / AReaL 风格异步 Rollout 编排器与有界陈旧度（Bounded Staleness）控制**。

---

## 1. OpenSandbox 三平面架构与 Credential Vault 安全流

在真实 Agentic RL 训练中，策略模型会在探索阶段生成任意 Python 代码或 SQL 查询。如果直接在宿主机进程 `exec()` 或把真实 API Token 放入环境变量，将面临三类致命风险：
- **死循环与资源耗尽**：策略生成 `while True:` 或笛卡尔积 SQL 拖垮整个训练节点；
- **文件系统与数据库污染**：跨 Trajectory 残留临时文件或通过 SQLite `ATTACH / LOAD_EXTENSION` 越权访问宿主机；
- **Prompt 注入与密钥外泄**：生成代码尝试打印 `os.environ` 或向外部域名回传敏感凭证。

本项目参考 **Alibaba OpenSandbox** 的三平面隔离思想，将执行环境解耦为 **Control Plane（控制面）**、**Data Plane（数据面）** 与 **Security / Egress Proxy Plane（安全与凭证代理面）**：

```mermaid
flowchart TB
    subgraph ControlPlane["Control Plane (Host Process)"]
        ORCH["AsyncRolloutOrchestrator / SandboxPool"]
        LIFE["Lifecycle Manager<br/>create / pause / resume / destroy"]
        VAULT["CredentialVault (Host Memory Only)<br/>Secret Store + NetworkPolicy + Output Scrubber"]
    end

    subgraph DataPlane["Data Plane (Isolated Sandbox Runtime)"]
        ENV["Sanitized Env Vars<br/>ORDERFLOW_API_TOKEN=osb_placeholder_redacted"]
        FS["Per-Sandbox TemporaryDirectory<br/>solution.py / test_public.py"]
        PY["Python Subprocess<br/>Timeout + Output Cap"]
        SQL["Isolated SQLite Engine<br/>SQL Guard + Progress Handler"]
    end

    subgraph EgressPlane["Security & Egress Proxy Plane"]
        POLICY{"NetworkPolicy Check<br/>Default-Deny + Host/Method Allowlist"}
        INJECT["On-the-Wire Header Injection<br/>Authorization: Bearer <real_secret>"]
        BLOCK["403 Blocked + Audit Event"]
        SCRUB["Output Scrubber<br/>Redact Accidental Secret Echo"]
    end

    ORCH --> LIFE
    LIFE --> DataPlane
    VAULT -->|"Only Dummy Placeholders"| ENV
    PY -->|"http_egress(host, method)"| POLICY
    POLICY -->|"Allowed Host & Bound Secret"| INJECT
    POLICY -->|"Unauthorized Host"| BLOCK
    INJECT -->|"Sanitized EgressResponse (no raw secret)"| PY
    PY -->|"stdout / stderr"| SCRUB
    SQL -->|"stdout / rows"| SCRUB
    SCRUB -->|"SandboxExecResult + egress_audit"| ORCH
```

### 1.1 Credential Vault 四重安全不变量
1. **沙箱内零真密钥（Placeholder-Only Env）**：`CredentialVault.build_sandbox_env()` 仅向子进程注入 `binding.placeholder`（例如 `osb_placeholder_orderflow_token_redacted`），真实密钥只保存在宿主机 `CredentialVault` 私有字典中，即便 Agent 执行 `print(os.environ)` 也看不到真密钥。
2. **默认拒绝网络出站（Default-Deny Egress）**：`NetworkPolicy(default_action="deny")` 校验目标 `host` 与 HTTP `method`，未显式放行的外联域名一律被拦截并返回 `403` 与 `blocked_reason`。
3. **在线请求头透明注入（On-the-Wire Injection）**：仅当目标主机命中 `CredentialBinding.target_hosts` 且通过白名单校验时，代理层在出站瞬间注入 `Authorization: Bearer <real_secret>`，并在返回的 `EgressResponse` 与审计日志中仅记录 `injected_credential="<binding.name>"`，绝不回显明文。
4. **输出脱敏清洗（Output Scrubbing）**：所有 `stdout` / `stderr` 在返回给 Agent 或写入轨迹前均经过 `vault.scrub_output(text)` 扫描，自动将任何意外泄漏的密钥字面量替换为 `[REDACTED:<binding.name>]`。

### 1.2 双后端统一协议（`BaseSandbox`）
通过 `src/sandbox_rlvr/sandbox/protocol.py` 定义的 `BaseSandbox` 抽象协议：
- **本地开发与 CI（`LocalSandbox`）**：零 Docker 依赖，基于独立 `TemporaryDirectory` + `subprocess` + 隔离 SQLite + `set_progress_handler` 超时中断，支持 Windows / Linux / AutoDL 开箱即用；
- **生产容器/K8s 集群（`OpenSandboxAdapter`）**：延迟导入官方 `opensandbox` Python SDK，复用同一套 `SandboxConfig`、`NetworkPolicy` 和 `CredentialVault` 契约无缝切换。

---

## 2. 多轮 Coding & SQL Step-level MDP 与可验证奖励（RLVR）

与传统单轮 QA 不同，真实软件工程与数据分析任务是**多轮交互的局部可观测马尔可夫决策过程（POMDP / Step-level MDP）**：

$$\mathcal{M} = (\mathcal{S}, \mathcal{A}, \mathcal{T}, R, \gamma)$$

- **状态空间 $\mathcal{S}$**：沙箱文件系统快照（代码任务）或 SQLite Schema（SQL 任务）+ 历史动作与观测序列 $h_t = (o_0, a_0, o_1, \dots, o_t)$。
- **动作空间 $\mathcal{A}$**：结构化工具调用 `AgentAction`，包含 `INSPECT`、`EDIT_FILE`、`RUN_PYTHON`、`RUN_TESTS`、`RUN_SQL`、`HTTP_EGRESS`、`SUBMIT`。
- **状态转移 $\mathcal{T}$**：由真实 `LocalSandbox` 执行确定性转移并返回 `stdout` / `stderr` / 测试结果 / 查询行。

```mermaid
sequenceDiagram
    participant Policy as Agent Policy (Student / LLM)
    participant Env as CodingSandboxEnv / SQLSandboxEnv
    participant SB as LocalSandbox + CredentialVault
    participant Verifier as CodeVerifier / SQLVerifier

    Env->>SB: reset(task) -> write starter files / init SQLite schema
    Env-->>Policy: o_0 (Task Prompt + Available Tools)

    loop Multi-Turn Interaction (t = 1..T_max)
        Policy->>Env: a_t (INSPECT / EDIT_FILE / RUN_TESTS / RUN_SQL)
        Env->>SB: execute in isolated sandbox
        SB-->>Env: SandboxExecResult (scrubbed stdout/stderr, duration_ms)
        Env-->>Policy: o_t + intermediate step_reward
    end

    Policy->>Env: SUBMIT
    Env->>Verifier: verify(task, sandbox)
    Verifier->>SB: run hidden_tests (Coding) / run_sql + exact row diff (SQL)
    SB-->>Verifier: pass_rate & diff report
    Verifier-->>Env: RewardBreakdown
    Env-->>Policy: Trajectory (turns, token_ids, old_logprobs, reward)
```

### 2.1 可验证复合奖励函数（`RewardBreakdown`）
最终轨迹奖励由可编程、不可欺骗的 Verifier 确定性计算：

$$R(\tau) = R_{\text{outcome}} + R_{\text{format}} + R_{\text{step}} - P_{\text{eff}} - P_{\text{overlong}} - P_{\text{sec}}$$

| 奖励项 | 计算规则 | 设计动机 |
|---|---|---|
| **$R_{\text{outcome}}$** | Coding：隐藏测试集通过率 `passed / total`（全通过额外满贯）；SQL：列名与结果集精确匹配（支持浮点 `1e-4` 容差与 `order_sensitive` 开关） | 消除 Reward Model 幻觉，提供客观 Ground-Truth 信号 |
| **$R_{\text{format}}$** | 动作 JSON / 工具格式合法性奖励 | 防止策略坍缩为无结构纯文本 |
| **$R_{\text{step}}$** | 合理使用 `INSPECT` 或 `RUN_TESTS` 验证的轻量过程引导奖励 | 鼓励先观察/测试再提交，而非盲猜 |
| **$P_{\text{eff}}$** | 超出必要轮数的步数惩罚 | 抑制无效空转工具调用 |
| **$P_{\text{overlong}}$** | **DAPO Soft Overlong Punishment**：长度在 `[L_thresh, L_max]` 之间线性软惩罚，超过 `L_max` 满额惩罚 | 防止推理链无限拉长（Length Explosion） |
| **$P_{\text{sec}}$** | 触发危险 SQL（`ATTACH` / `LOAD_EXTENSION`）或企图外泄凭证时施加负惩罚 | 将沙箱安全合规性直接内化为 RL 对齐目标 |

---

## 3. 四路 RLVR 后训练算法严格数学对比

给定同一个任务提示 $q$ 采样出的一组 $G$ 条轨迹 $\{y_i\}_{i=1}^G$，记策略 $\pi_\theta$ 在第 $i$ 条轨迹第 $t$ 个 Token 上的概率为 $\pi_\theta(y_{i,t} \mid q, y_{i,<t})$，旧采样策略为 $\pi_{\theta_{\text{old}}}$，参考策略为 $\pi_{\text{ref}}$，教师策略为 $\pi_{\text{teacher}}$。

定义 **Token 级重要性采样比**：

$$r_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid q, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid q, y_{i,<t})} = \exp\!\big(\log \pi_\theta(y_{i,t}) - \log \pi_{\theta_{\text{old}}}(y_{i,t})\big)$$

组内标准化优势（Group-Relative Advantage）：

$$\hat{A}_i = \frac{R(q, y_i) - \operatorname{mean}(\{R(q, y_j)\}_{j=1}^G)}{\operatorname{std}(\{R(q, y_j)\}_{j=1}^G) + \varepsilon}$$

### 3.1 Vanilla GRPO（DeepSeek-R1 风格基线）
- **核心目标函数**（序列内先求均值、再跨序列求均值；对称裁剪 $[\,1-\epsilon,\, 1+\epsilon\,]$ + Schulman $k_3$ KL 正则）：

$$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G} \sum_{i=1}^G \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \left[ \min\!\Big(r_{i,t}(\theta)\hat{A}_i,\; \operatorname{clip}\big(r_{i,t}(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\hat{A}_i\Big) - \beta\, \mathbb{D}_{\text{KL}}^{k_3}\!\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big) \right]$$

其中无偏非负的 **Schulman $k_3$ KL 估计器**为：

$$\mathbb{D}_{\text{KL}}^{k_3}(\pi_\theta \,\|\, \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1 = \exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1$$

- **工程痛点**：
  1. 当组内 $G$ 条轨迹全对或全错时，$\operatorname{std}(R)=0 \Rightarrow \hat{A}_i = 0$（**零方差组退化**），浪费梯度步；
  2. 对称裁剪限制了低概率但高价值的探索 Token 抬头（**熵坍缩**）；
  3. 样本级均值 $\frac{1}{|y_i|}$ 稀释了长推理链中单个关键 Token 的梯度权重。

### 3.2 ByteDance DAPO（Decoupled Clip & Dynamic sAmpling Policy Optimization）
DAPO 针对 GRPO 的四大缺陷引入四项精准改进：
1. **Clip-Higher（非对称解耦裁剪）**：放宽上界 $\epsilon_{\text{high}} > \epsilon_{\text{low}}$（默认 $\epsilon_{\text{low}}=0.20, \epsilon_{\text{high}}=0.28$），允许正优势探索 Token 获得更大概率提升，防止熵过早坍缩；
2. **Dynamic Sampling（动态采样过滤）**：丢弃 $\operatorname{std}(R_i) \approx 0$ 的零方差组并触发重采样，保证每个有效更新批都有非零策略梯度信号；
3. **Token-Level Policy Gradient Loss**：按批次中所有活跃 Token 总数 $\sum_{i \in \mathcal{G}_{\text{active}}} |y_i|$ 统一归一化，而非逐序列平均；
4. **Overlong Reward Shaping**：对超过阈值 $L_{\text{thresh}}$ 的冗余轨迹施加软长度惩罚：

$$P_{\text{overlong}}(|y|) = \begin{cases} 0, & |y| \le L_{\text{thresh}} \\ \frac{|y| - L_{\text{thresh}}}{L_{\max} - L_{\text{thresh}}} \cdot P_{\max}, & L_{\text{thresh}} < |y| < L_{\max} \\ P_{\max}, & |y| \ge L_{\max} \end{cases}$$

- **核心目标函数**：

$$\mathcal{J}_{\text{DAPO}}(\theta) = \frac{1}{\sum_{i \in \mathcal{G}_{\text{active}}} |y_i|} \sum_{i \in \mathcal{G}_{\text{active}}} \sum_{t=1}^{|y_i|} \min\!\Big(r_{i,t}(\theta)\hat{A}_i,\; \operatorname{clip}\big(r_{i,t}(\theta),\, 1-\epsilon_{\text{low}},\, 1+\epsilon_{\text{high}}\big)\hat{A}_i\Big)$$

### 3.3 Qwen GSPO（Group Sequence Policy Optimization）
Qwen 团队指出：GRPO/DAPO 的奖励和优势 $\hat{A}_i$ 定义在**序列级**，但重要性采样比 $r_{i,t}(\theta)$ 却定义在**Token 级**，粒度错配在长多轮 Agent 轨迹和 MoE 路由波动下会引发剧烈的方差放大与训练崩塌。

GSPO 将重要性比率提升至**长度归一化的序列级几何平均**：

$$s_i(\theta) = \left(\frac{\pi_\theta(y_i \mid q)}{\pi_{\theta_{\text{old}}}(y_i \mid q)}\right)^{\frac{1}{|y_i|}} = \exp\!\left( \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \big(\log \pi_\theta(y_{i,t}) - \log \pi_{\theta_{\text{old}}}(y_{i,t})\big) \right)$$

- **核心目标函数**（序列级裁剪，由于序列均值比率方差显著小于单 Token 比率，裁剪半径大幅收窄至 $\epsilon_{\text{gspo}} \approx 3\times 10^{-4} \sim 4\times 10^{-3}$）：

$$\mathcal{J}_{\text{GSPO}}(\theta) = \frac{1}{G} \sum_{i=1}^G \min\!\Big(s_i(\theta)\hat{A}_i,\; \operatorname{clip}\big(s_i(\theta),\, 1-\epsilon_{\text{gspo}},\, 1+\epsilon_{\text{gspo}}\big)\hat{A}_i\Big)$$

- **核心优势**：大幅降低多轮长序列重要性比率方差（`mean_ratio_std` 显著低于 Token 级算法），对异步 Rollout 陈旧策略（Off-Policy Lag）具备天然鲁棒性。

### 3.4 Thinking Machines OPD（On-Policy Distillation）
纯 RLVR 仅在轨迹末尾给出 1 个标量结果（稀疏奖励：每条轨迹仅 1 bit 级别反馈），样本效率受限。**Thinking Machines Lab** 提出的 **On-Policy Distillation** 让**学生策略 $\pi_\theta$ 在真实沙箱中 On-Policy 采样自身轨迹**，由更强教师策略 $\pi_{\text{teacher}}$ 对学生生成的每一个 Token 给出反向 KL 逐 Token 密集优势：

$$A_{i,t}^{\text{OPD}} = \log \pi_{\text{teacher}}(y_{i,t} \mid q, y_{i,<t}) - \log \pi_{\theta}(y_{i,t} \mid q, y_{i,<t}) = -\,\mathbb{D}_{\text{KL}}^{\text{rev}}(t)$$

结合 RLVR 真实沙箱验证结果优势 $\hat{A}_i^{\text{RLVR}}$（权重 $\alpha = \text{opd\_outcome\_weight}$）：

$$A_{i,t}^{\text{hybrid}} = A_{i,t}^{\text{OPD}} + \alpha \cdot \hat{A}_i^{\text{RLVR}}$$

- **核心目标函数**（Token 级反向 KL 最小化 + RLVR 结果对齐）：

$$\mathcal{L}_{\text{OPD}}(\theta) = -\frac{1}{\sum_{i=1}^G |y_i|} \sum_{i=1}^G \sum_{t=1}^{|y_i|} \operatorname{sg}\!\big(A_{i,t}^{\text{hybrid}}\big) \cdot \log \pi_\theta(y_{i,t} \mid q, y_{i,<t})$$

- **核心优势**：相比离线 SFT 避免 Exposure Bias（因为轨迹来自学生自身与沙箱的真实交互），相比纯结果 RLVR 将反馈信息密度提升 $|y_i|\times$，因此在极少训练步数内即可收敛。

---

## 4. SkyRL / AReaL 风格异步 Rollout 与有界陈旧度控制

在多轮 Coding/SQL Agentic RL 中，最长的那条沙箱执行（例如 4 轮测试编译 + 慢查询）会形成**长尾木桶效应（Straggler Problem）**，让昂贵的 GPU Learner 长时间空转等待。

参考 **SkyRL** 与 **AReaL** 的异步解耦架构，本项目在 `src/sandbox_rlvr/training/async_rollout.py` 实现了带版本追踪的异步 Rollout 编排：

```mermaid
flowchart LR
    subgraph RolloutWorkers["Async Sandbox Rollout Workers (SandboxPool)"]
        W1["Worker 1 (v=10)<br/>Coding Multi-Turn"]
        W2["Worker 2 (v=10)<br/>SQL Multi-Turn"]
        W3["Worker 3 (v=8)<br/>Straggler Episode"]
    end

    subgraph QueueGate["Bounded Staleness & Dynamic Sampling Gate"]
        STALE{"Staleness Check<br/>v_curr - v_traj <= max_staleness?"}
        DROP["Drop Stale Trajectory<br/>(increment dropped_stale_trajectories)"]
        DYN{"DAPO Dynamic Filter<br/>std(group_rewards) > 0?"}
        RETRY["Trigger Resample Retry"]
    end

    subgraph Trainer["RLVR Learner (GRPO / DAPO / GSPO / OPD)"]
        LOSS["compute_rlvr_step()"]
        STEP["Optimizer Update<br/>policy_version: v -> v+1"]
    end

    W1 --> STALE
    W2 --> STALE
    W3 --> STALE
    STALE -->|"Yes (<= max_staleness)"| DYN
    STALE -->|"No (> max_staleness)"| DROP
    DYN -->|"Valid Variance"| LOSS
    DYN -->|"Zero-Var & DAPO enabled"| RETRY
    RETRY -.-> RolloutWorkers
    LOSS --> STEP
    STEP -.->|"Publish new policy snapshot (v+1)"| RolloutWorkers
```

### 关键机制
1. **并发沙箱池（`SandboxPool`）**：通过 `asyncio.Semaphore` + `asyncio.to_thread` 并发驱动多个隔离 `LocalSandbox` 实例，统一统计吞吐、超时率与平均沙箱延迟（`avg_sandbox_ms`）。
2. **策略版本号与有界陈旧度（Bounded Staleness）**：每条 `Trajectory` 记录采样时的 `policy_version` 与 `stale_steps = current_version - policy_version`。当 `stale_steps > max_staleness`（默认 `2`）时自动丢弃过旧离策略轨迹，在异步吞吐与重要性采样稳定性之间取得平衡。
3. **CPU/GPU 同构切换**：
   - 本地零 GPU 环境下，通过 `DifferentiableAgentPolicy`（纯 NumPy 可微策略）+ 真实 `LocalSandbox` 运行完整 4 路消融实验；
   - AutoDL GPU 环境下，通过 `torch_trainer.py`（PyTorch + HuggingFace `transformers` + `peft` LoRA）复用同一套环境、沙箱 Verifier 与数学目标函数直接微调 `Qwen2.5-Coder` / `Qwen3`。

# AutoDL GPU 部署与 Qwen + LoRA RLVR 实战运行指南

本指南面向 **AutoDL 云算力平台（单卡 RTX 4090 24GB / 4x RTX 4090 / A100）**，演示如何将本项目的真实沙箱 RLVR 训练管线（GRPO / DAPO / GSPO / OPD）一键接入 `Qwen/Qwen2.5-Coder-1.5B-Instruct` 或 `Qwen/Qwen3-1.7B` + LoRA 进行真实大模型后训练，并说明如何可选对接真实 **OpenSandbox** 容器/K8s 服务。

---

## 1. AutoDL 推荐镜像与硬件选型

| 规模档位 | 推荐显卡 | 推荐模型 | 推荐算法 | 预计显存占用 |
|---|---|---|---|---|
| **轻量快速验证（推荐）** | 1x RTX 4090 (24GB) | `Qwen/Qwen2.5-Coder-1.5B-Instruct` 或 `Qwen/Qwen3-1.7B` | `gspo` / `dapo` | ~11–15 GB |
| **OPD 教师-学生蒸馏** | 1x RTX 4090 (24GB) 或 2x 4090 | Student: `Qwen2.5-Coder-1.5B-Instruct`<br/>Teacher: `Qwen2.5-Coder-3B/7B-Instruct` | `opd` | ~18–22 GB (LoRA + bf16) |
| **进阶规模** | 4x RTX 4090 / 1x A100 80GB | `Qwen/Qwen2.5-Coder-7B-Instruct` 或 `Qwen/Qwen3-8B` | `gspo` / `dapo` | ~38–55 GB |

- **基础镜像**：AutoDL 官方 `PyTorch 2.3+ / Python 3.12 / CUDA 12.1+` 镜像。
- **数据盘建议**：将 HuggingFace 缓存与输出目录指向 `/root/autodl-tmp`，避免占满系统盘。

---

## 2. 环境初始化与依赖安装

SSH 登录 AutoDL 实例后执行：

```bash
# 1. 开启 AutoDL 学术加速（如有需要）并设置国内 HuggingFace 镜像
source /etc/network_turbo 2>/dev/null || true
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/root/autodl-tmp/hf_cache
mkdir -p $HF_HOME

# 2. 进入项目目录（上传或 git clone sandbox-rlvr-agent 到 /root/autodl-tmp/）
cd /root/autodl-tmp/sandbox-rlvr-agent

# 3. 安装核心包与 GPU 依赖（torch / transformers / peft / accelerate）
pip install -e ".[dev,gpu]"

# 4. 可选：如需连接真实 OpenSandbox Server，额外安装 opensandbox SDK
# pip install -e ".[opensandbox]"
```

### 2.1 先运行 CPU 沙箱自检与 Dry-Run（确保零环境坑）

```bash
# 验证 20 个 Coding + SQL 沙箱任务与单元测试
pytest -v

# 验证 GPU 训练脚本参数解析与配置加载（不下载模型权重，秒级完成）
python scripts/train_gpu.py --config configs/autodl_qwen_rlvr.yaml --dry-run
```

---

## 3. 启动真实 Qwen + LoRA RLVR 训练

核心配置文件位于 [`configs/autodl_qwen_rlvr.yaml`](configs/autodl_qwen_rlvr.yaml)。

### 3.1 单卡 RTX 4090 运行 GSPO（推荐默认）

```bash
python scripts/train_gpu.py \
  --config configs/autodl_qwen_rlvr.yaml \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --algorithm gspo
```

### 3.2 切换不同后训练算法进行对比

```bash
# 1) Vanilla GRPO 基线
python scripts/train_gpu.py --config configs/autodl_qwen_rlvr.yaml --algorithm grpo

# 2) ByteDance DAPO (Clip-Higher + Dynamic Sampling + Token-Level Loss + Overlong Shaping)
python scripts/train_gpu.py --config configs/autodl_qwen_rlvr.yaml --algorithm dapo

# 3) Qwen GSPO (Sequence-Level Length-Normalized Importance Ratio)
python scripts/train_gpu.py --config configs/autodl_qwen_rlvr.yaml --algorithm gspo

# 4) Thinking Machines OPD (On-Policy Distillation, 需指定更强 Teacher 模型)
python scripts/train_gpu.py \
  --config configs/autodl_qwen_rlvr.yaml \
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
  --algorithm opd
```

> **提示**：也可将 `--model` 替换为 `Qwen/Qwen3-1.7B`（无需改代码）。若在 `autodl_qwen_rlvr.yaml` 中遇到显存紧张，可将 `rlvr.group_size` 从 `4` 调至 `2`，或开启 `model.gradient_checkpointing: true`。

### 3.3 多卡（4x RTX 4090）启动参考

```bash
accelerate launch --num_processes 4 scripts/train_gpu.py \
  --config configs/autodl_qwen_rlvr.yaml \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --algorithm gspo
```

---

## 4. 可选：接入真实 OpenSandbox Docker / K8s 执行集群

默认配置使用 `sandbox.backend: "local"`（隔离临时目录 + 子进程 + SQLite 超时护栏），在 AutoDL 无 Docker 权限环境下也能零配置稳定运行。

如果你部署在具备 Docker 或 Kubernetes 权限的云主机/集群上，可以切换到真实 **OpenSandbox Server**：

```bash
# 1. 启动 OpenSandbox Server（示例，按官方 OpenSandbox 文档配置镜像与端口）
# 参考: https://github.com/alibaba/OpenSandbox
export OPENSANDBOX_DOMAIN="http://127.0.0.1:8080"
export OPENSANDBOX_API_KEY="your-opensandbox-api-key"

# 2. 安装可选 SDK
pip install -e ".[opensandbox]"

# 3. 修改 configs/autodl_qwen_rlvr.yaml 中的 sandbox.backend 为 "opensandbox"
#    系统将通过 src/sandbox_rlvr/sandbox/opensandbox_adapter.py 自动桥接：
#    - Sandbox.create(...)
#    - NetworkPolicy (默认拒绝 + 白名单出站)
#    - CredentialVault 代理注入规则 (configs/sandbox_security.yaml)
```

---

## 5. 在 AutoDL 上打开交互式 Workbench（端口 1955）

1. 在 AutoDL 终端启动 FastAPI Workbench：
```bash
python scripts/rlvr_cli.py serve --host 0.0.0.0 --port 1955
```
2. 使用 AutoDL 控制台自带的 **自定义服务 / SSH 端口转发** 将远端 `1955` 映射到本地：
```bash
ssh -CNg -L 1955:127.0.0.1:1955 root@<your-autodl-host> -p <your-port>
```
3. 本地浏览器访问 `http://127.0.0.1:1955`，即可实时查看：
   - 20 道 Coding & SQL 沙箱任务与 Verifier 详情；
   - 在线 Python / SQL 隔离沙箱执行器；
   - OpenSandbox Credential Vault 零信任密钥隔离实时演示；
   - GRPO / DAPO / GSPO / OPD 四路消融指标面板。

---

## 6. 常见问题排查（Troubleshooting）

1. **HuggingFace 下载超时**：确认已执行 `export HF_ENDPOINT=https://hf-mirror.com` 或使用 ModelScope 下载权重到本地目录后通过 `--model /root/autodl-tmp/models/Qwen2.5-Coder-1.5B-Instruct` 加载。
2. **OOM（CUDA Out of Memory）**：检查 `torch_dtype: "bfloat16"` 与 `gradient_checkpointing: true` 是否开启；将 `generation.max_new_tokens` 降至 `384` 或 `rlvr.group_size` 降至 `2`。
3. **沙箱子进程超时过多**：在 `configs/autodl_qwen_rlvr.yaml` 中将 `sandbox.timeout_seconds` 从 `8.0` 适度提高到 `12.0`。
4. **验证本机消融结果**：GPU 开跑前建议先用 `python scripts/run_ablation.py --quick` 确认 `outputs/ablation_metrics.json` 与 `outputs/ablation_report.md` 正常落盘。

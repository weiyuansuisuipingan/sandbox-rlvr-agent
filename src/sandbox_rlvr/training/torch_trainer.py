"""Production Dual-GPU PyTorch + HuggingFace Transformers + PEFT (LoRA) RLVR Trainer.

Designed for 1x or 2x RTX 4090/4090D (24GB/48GB) and A100/A800 GPUs on AutoDL with:
  - OOM-safe fused `-F.cross_entropy` token log-prob computation (avoids 12GB+
    full-vocab `F.log_softmax` allocations on Qwen2.5's 151,665 vocabulary)
  - Micro-batch gradient accumulation (`micro_batch_size`)
  - Zero-overhead reference policy via PEFT `model.disable_adapter()`
  - Dual-GPU Disaggregated Architecture (2x 4090D):
      * GRPO / DAPO / GSPO: `cuda:0` Trainer (LoRA + grad checkpointing + AdamW),
        `cuda:1` Dedicated Rollout Replica (bf16 + KV cache) with LoRA weight sync
      * OPD (On-Policy Distillation): `cuda:0` Student (`Qwen2.5-Coder-1.5B-Instruct`),
        `cuda:1` Frozen Teacher (`Qwen2.5-Coder-7B-Instruct`)
  - Exact tensor implementations of GRPO, DAPO, GSPO, and OPD
  - Real `LocalSandbox` execution & hidden unit-test / SQLite result verification

IMPORTANT: All `torch`, `transformers`, and `peft` imports are strictly lazy so this
module imports cleanly on CPU-only machines without PyTorch installed.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import random
import re
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from sandbox_rlvr.schemas import (
    RLAlgorithmName,
    RewardBreakdown,
    SandboxConfig,
    TaskDomain,
    TaskSpec,
)


def is_torch_available() -> bool:
    """Return True iff torch is importable in the current Python environment."""
    return importlib.util.find_spec("torch") is not None


def is_gpu_stack_available() -> dict[str, bool]:
    """Check availability of optional GPU training dependencies without importing them."""
    return {
        "torch": importlib.util.find_spec("torch") is not None,
        "transformers": importlib.util.find_spec("transformers") is not None,
        "peft": importlib.util.find_spec("peft") is not None,
        "accelerate": importlib.util.find_spec("accelerate") is not None,
    }


def _require_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed in this environment. Install GPU extras via "
            "`pip install -e '.[gpu]'` on a CUDA machine (see AUTODL_RUN_GUIDE.md)."
        ) from exc
    return torch


# ---------------------------------------------------------------------------
# Prompt Building & Code / SQL Extraction (pure Python, CPU-testable)
# ---------------------------------------------------------------------------


def build_task_messages(task: TaskSpec) -> list[dict[str, str]]:
    """Build chat messages for Coding or SQL RLVR rollouts."""
    if task.domain == TaskDomain.CODING:
        starter_code = task.starter_files.get(task.target_file, "")
        system = (
            "You are an expert Python systems engineer. "
            "Fix the bug or implement the required behavior cleanly and concisely. "
            "Output ONLY the complete corrected Python file inside a single ```python ... ``` code block."
        )
        user_parts = [
            f"Task: {task.title}",
            f"Requirements:\n{task.prompt}",
            f"Target file: `{task.target_file}`",
            f"Starter code:\n```python\n{starter_code}\n```",
        ]
        if task.public_tests.strip():
            user_parts.append(f"Public tests:\n```python\n{task.public_tests.strip()}\n```")
        user_parts.append(
            "Return the complete fixed Python code in one ```python ... ``` block. Do not add extra prose."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]

    system = (
        "You are an expert SQLite data engineer. "
        "Write a single valid, read-only SQLite SELECT query that exactly answers the requirement. "
        "Output ONLY the SQL query inside a single ```sql ... ``` code block."
    )
    user_parts = [
        f"Task: {task.title}",
        f"Requirements:\n{task.prompt}",
        f"SQLite Schema:\n```sql\n{task.schema_sql.strip()}\n```",
    ]
    if task.expected_columns:
        user_parts.append(f"Expected output columns (exact names & order): {', '.join(task.expected_columns)}")
    if task.order_sensitive:
        user_parts.append("Note: Row ordering IS strict—include an explicit ORDER BY clause.")
    user_parts.append("Return ONLY the SQLite query inside one ```sql ... ``` block.")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


_PYTHON_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_SQL_BLOCK_RE = re.compile(r"```(?:sql|sqlite)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_GENERIC_BLOCK_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)


def extract_code_or_sql(text: str, domain: TaskDomain) -> tuple[str, bool]:
    """Extract Python code or SQL query from model completion.

    Returns `(extracted_payload, format_valid)`.
    """
    raw = (text or "").strip()
    if not raw:
        return "", False

    if domain == TaskDomain.CODING:
        matches = _PYTHON_BLOCK_RE.findall(raw)
        if matches:
            return matches[-1].strip(), True
        generic = _GENERIC_BLOCK_RE.findall(raw)
        if generic:
            return generic[-1].strip(), True
        if "def " in raw or "class " in raw:
            return raw, False
        return raw, False

    matches = _SQL_BLOCK_RE.findall(raw)
    if matches:
        return matches[-1].strip(), True
    generic = _GENERIC_BLOCK_RE.findall(raw)
    if generic:
        return generic[-1].strip(), True
    # Fallback: extract from first SELECT / WITH
    m = re.search(r"\b(WITH|SELECT)\b.*", raw, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(0).strip(), False
    return raw, False


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TorchRLVRConfig(BaseModel):
    """Configuration for GPU PyTorch + LoRA RLVR post-training."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    teacher_model_name: str | None = "Qwen/Qwen2.5-Coder-7B-Instruct"
    algorithm: RLAlgorithmName = RLAlgorithmName.GSPO

    # Dual-GPU disaggregated layout (2x RTX 4090D)
    dual_gpu_disaggregated: bool = True
    rollout_sync_interval: int = 1
    micro_batch_size: int = 2
    sandbox_workers: int = 8

    # LoRA hyperparameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # Optimization & precision
    learning_rate: float = 1.5e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    bf16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42

    # Rollout & RLVR hyperparameters
    num_steps: int = 16
    group_size: int = 4
    tasks_per_step: int = 4
    max_new_tokens: int = 512
    temperature: float = 0.8
    top_p: float = 0.95
    clip_eps_low: float = 0.2
    clip_eps_high: float = 0.28
    gspo_clip_eps: float = 0.004
    kl_beta: float = 0.02
    opd_outcome_weight: float = 0.35
    dynamic_sampling: bool = True
    max_staleness: int = 2
    overlong_threshold: int = 360
    overlong_max_len: int = 512

    # Runtime & checkpointing
    sandbox_backend: str = "local"
    timeout_seconds: float = 8.0
    output_dir: str = "outputs/gpu_rlvr"
    save_every: int = 16
    eval_every: int = 8


# ---------------------------------------------------------------------------
# Exact PyTorch RLVR Losses
# ---------------------------------------------------------------------------


def torch_schulman_k3_kl(logp: Any, ref_logp: Any) -> Any:
    """Elementwise Schulman k3 KL estimator: exp(ref - logp) - (ref - logp) - 1 >= 0."""
    torch = _require_torch()
    delta = torch.clamp(ref_logp - logp, -20.0, 20.0)
    return torch.exp(delta) - delta - 1.0


def torch_grpo_loss(
    logp: Any,
    old_logp: Any,
    ref_logp: Any | None,
    advantages: Any,
    mask: Any,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
) -> tuple[Any, dict[str, float]]:
    """Exact Vanilla GRPO tensor loss."""
    torch = _require_torch()
    adv = advantages.unsqueeze(-1) if advantages.dim() == 1 else advantages
    lengths = torch.clamp(mask.sum(dim=-1), min=1.0)

    log_ratio = torch.clamp(logp - old_logp, -20.0, 20.0)
    ratio = torch.exp(log_ratio)
    ratio_clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    surr1 = ratio * adv
    surr2 = ratio_clipped * adv
    pg_obj = torch.minimum(surr1, surr2)

    per_seq_pg = -(pg_obj * mask).sum(dim=-1) / lengths
    pg_loss = per_seq_pg.mean()

    kl_loss = torch.zeros((), device=logp.device, dtype=logp.dtype)
    mean_kl = 0.0
    if ref_logp is not None:
        kl_tok = torch_schulman_k3_kl(logp, ref_logp)
        per_seq_kl = (kl_tok * mask).sum(dim=-1) / lengths
        mean_kl = float(per_seq_kl.mean().detach().item())
        if kl_beta > 0.0:
            kl_loss = kl_beta * per_seq_kl.mean()

    loss = pg_loss + kl_loss
    active_mask = mask > 0.5
    clip_frac = float(((surr2 < surr1) & active_mask).float().sum().item() / max(1.0, float(mask.sum().item())))
    ratio_std = float(ratio[active_mask].detach().std().item()) if active_mask.sum().item() > 1 else 0.0
    return loss, {
        "loss": float(loss.detach().item()),
        "mean_kl": mean_kl,
        "clip_fraction": clip_frac,
        "mean_ratio_std": ratio_std,
    }


def torch_dapo_loss(
    logp: Any,
    old_logp: Any,
    ref_logp: Any | None,
    advantages: Any,
    mask: Any,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.0,
) -> tuple[Any, dict[str, float]]:
    """Exact DAPO tensor loss: asymmetric Clip-Higher + token-level loss normalization."""
    torch = _require_torch()
    adv = advantages.unsqueeze(-1) if advantages.dim() == 1 else advantages
    total_tokens = torch.clamp(mask.sum(), min=1.0)

    log_ratio = torch.clamp(logp - old_logp, -20.0, 20.0)
    ratio = torch.exp(log_ratio)
    ratio_clipped = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)

    surr1 = ratio * adv
    surr2 = ratio_clipped * adv
    pg_obj = torch.minimum(surr1, surr2)

    pg_loss = -(pg_obj * mask).sum() / total_tokens

    kl_loss = torch.zeros((), device=logp.device, dtype=logp.dtype)
    mean_kl = 0.0
    if ref_logp is not None:
        kl_tok = torch_schulman_k3_kl(logp, ref_logp)
        mean_kl = float(((kl_tok * mask).sum() / total_tokens).detach().item())
        if kl_beta > 0.0:
            kl_loss = kl_beta * (kl_tok * mask).sum() / total_tokens

    loss = pg_loss + kl_loss
    active_mask = mask > 0.5
    clip_frac = float(((surr2 < surr1) & active_mask).float().sum().item() / max(1.0, float(mask.sum().item())))
    ratio_std = float(ratio[active_mask].detach().std().item()) if active_mask.sum().item() > 1 else 0.0
    return loss, {
        "loss": float(loss.detach().item()),
        "mean_kl": mean_kl,
        "clip_fraction": clip_frac,
        "mean_ratio_std": ratio_std,
    }


def torch_gspo_loss(
    logp: Any,
    old_logp: Any,
    ref_logp: Any | None,
    advantages: Any,
    mask: Any,
    gspo_clip_eps: float = 0.004,
    kl_beta: float = 0.02,
) -> tuple[Any, dict[str, float]]:
    """Exact Qwen GSPO tensor loss with length-normalized geometric-mean sequence ratio."""
    torch = _require_torch()
    adv = advantages.squeeze(-1) if advantages.dim() > 1 else advantages
    lengths = torch.clamp(mask.sum(dim=-1), min=1.0)

    mean_log_diff = ((logp - old_logp) * mask).sum(dim=-1) / lengths
    seq_ratio = torch.exp(torch.clamp(mean_log_diff, -20.0, 20.0))
    seq_ratio_clipped = torch.clamp(seq_ratio, 1.0 - gspo_clip_eps, 1.0 + gspo_clip_eps)

    surr1 = seq_ratio * adv
    surr2 = seq_ratio_clipped * adv
    pg_loss = -torch.minimum(surr1, surr2).mean()

    kl_loss = torch.zeros((), device=logp.device, dtype=logp.dtype)
    mean_kl = 0.0
    if ref_logp is not None:
        kl_tok = torch_schulman_k3_kl(logp, ref_logp)
        per_seq_kl = (kl_tok * mask).sum(dim=-1) / lengths
        mean_kl = float(per_seq_kl.mean().detach().item())
        if kl_beta > 0.0:
            kl_loss = kl_beta * per_seq_kl.mean()

    loss = pg_loss + kl_loss
    clip_frac = float((surr2 < surr1).float().mean().item())
    seq_ratio_std = float(seq_ratio.detach().std().item()) if seq_ratio.numel() > 1 else 0.0
    active_mask = mask > 0.5
    tok_ratio = torch.exp(torch.clamp(logp - old_logp, -20.0, 20.0))
    tok_ratio_std = float(tok_ratio[active_mask].detach().std().item()) if active_mask.sum().item() > 1 else 0.0
    return loss, {
        "loss": float(loss.detach().item()),
        "mean_kl": mean_kl,
        "clip_fraction": clip_frac,
        "mean_ratio_std": seq_ratio_std,
        "token_ratio_std": tok_ratio_std,
    }


def torch_opd_loss(
    student_logp: Any,
    old_logp: Any,
    teacher_logp: Any,
    outcome_advantages: Any | None,
    mask: Any,
    outcome_weight: float = 0.35,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.28,
    advantage_clip: float = 5.0,
) -> tuple[Any, dict[str, float]]:
    """Exact Thinking Machines OPD tensor loss: dense reverse-KL token advantages."""
    torch = _require_torch()
    total_tokens = torch.clamp(mask.sum(), min=1.0)

    with torch.no_grad():
        opd_adv = torch.clamp(teacher_logp - student_logp, -advantage_clip, advantage_clip)
        if outcome_advantages is not None and outcome_weight > 0.0:
            out_adv = (
                outcome_advantages.unsqueeze(-1)
                if outcome_advantages.dim() == 1
                else outcome_advantages
            )
            w = float(max(0.0, min(1.0, outcome_weight)))
            token_adv = (1.0 - w) * opd_adv + w * out_adv
        else:
            token_adv = opd_adv

    log_ratio = torch.clamp(student_logp - old_logp, -20.0, 20.0)
    ratio = torch.exp(log_ratio)
    ratio_clipped = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)

    surr1 = ratio * token_adv
    surr2 = ratio_clipped * token_adv
    pg_loss = -(torch.minimum(surr1, surr2) * mask).sum() / total_tokens

    teacher_kl = torch_schulman_k3_kl(student_logp, teacher_logp)
    mean_kl = float(((teacher_kl * mask).sum() / total_tokens).detach().item())
    active_mask = mask > 0.5
    clip_frac = float(((surr2 < surr1) & active_mask).float().sum().item() / max(1.0, float(mask.sum().item())))
    ratio_std = float(ratio[active_mask].detach().std().item()) if active_mask.sum().item() > 1 else 0.0
    return pg_loss, {
        "loss": float(pg_loss.detach().item()),
        "mean_kl": mean_kl,
        "clip_fraction": clip_frac,
        "mean_ratio_std": ratio_std,
    }


def compute_torch_rlvr_loss(
    algorithm: RLAlgorithmName | str,
    logp: Any,
    old_logp: Any,
    ref_logp: Any | None,
    advantages: Any,
    mask: Any,
    config: TorchRLVRConfig,
    teacher_logp: Any | None = None,
) -> tuple[Any, dict[str, float]]:
    """Unified PyTorch RLVR loss dispatcher for GRPO, DAPO, GSPO, and OPD."""
    algo = algorithm if isinstance(algorithm, RLAlgorithmName) else RLAlgorithmName(str(algorithm).lower())
    if algo == RLAlgorithmName.GRPO:
        return torch_grpo_loss(
            logp=logp,
            old_logp=old_logp,
            ref_logp=ref_logp,
            advantages=advantages,
            mask=mask,
            clip_eps=config.clip_eps_low,
            kl_beta=config.kl_beta,
        )
    if algo == RLAlgorithmName.DAPO:
        return torch_dapo_loss(
            logp=logp,
            old_logp=old_logp,
            ref_logp=ref_logp,
            advantages=advantages,
            mask=mask,
            clip_eps_low=config.clip_eps_low,
            clip_eps_high=config.clip_eps_high,
            kl_beta=0.0,
        )
    if algo == RLAlgorithmName.GSPO:
        return torch_gspo_loss(
            logp=logp,
            old_logp=old_logp,
            ref_logp=ref_logp,
            advantages=advantages,
            mask=mask,
            gspo_clip_eps=config.gspo_clip_eps,
            kl_beta=config.kl_beta,
        )
    if algo == RLAlgorithmName.OPD:
        t_lp = teacher_logp if teacher_logp is not None else (ref_logp if ref_logp is not None else old_logp)
        return torch_opd_loss(
            student_logp=logp,
            old_logp=old_logp,
            teacher_logp=t_lp,
            outcome_advantages=advantages,
            mask=mask,
            outcome_weight=config.opd_outcome_weight,
            clip_eps_low=config.clip_eps_low,
            clip_eps_high=config.clip_eps_high,
        )
    raise ValueError(f"Unsupported algorithm: {algorithm!r}")


# ---------------------------------------------------------------------------
# Dual-GPU LoRA RLVR Trainer
# ---------------------------------------------------------------------------


class TorchLoRARLVRTrainer:
    """Dual-GPU RLVR post-trainer using HuggingFace Transformers + PEFT LoRA.

    Hardware topology on 2x RTX 4090D (48GB):
      - `cuda:0`: Training Policy (LoRA + grad checkpointing + fused cross_entropy +
        `disable_adapter()` reference policy)
      - `cuda:1`:
          * For GRPO / DAPO / GSPO (`dual_gpu_disaggregated=True`): Dedicated fast
            Rollout Replica (`use_cache=True`, bf16) synced via LoRA state_dict
          * For OPD: Frozen `Qwen2.5-Coder-7B-Instruct` Teacher model
    """

    def __init__(self, config: TorchRLVRConfig) -> None:
        self.config = config
        self.model: Any = None
        self.rollout_model: Any = None
        self.teacher_model: Any = None
        self.tokenizer: Any = None
        self.optimizer: Any = None
        self.device: str = "cpu"
        self.aux_device: str = "cpu"
        self.num_gpus: int = 0
        self.global_step: int = 0
        self.policy_version: int = 0
        self.rollout_policy_version: int = 0

    def describe_plan(self) -> dict[str, Any]:
        """Return a dry-run execution plan without requiring PyTorch to be installed."""
        deps = is_gpu_stack_available()
        return {
            "model_name": self.config.model_name,
            "teacher_model_name": self.config.teacher_model_name,
            "algorithm": self.config.algorithm.value,
            "dual_gpu_disaggregated": self.config.dual_gpu_disaggregated,
            "micro_batch_size": self.config.micro_batch_size,
            "lora": {
                "r": self.config.lora_r,
                "alpha": self.config.lora_alpha,
                "dropout": self.config.lora_dropout,
                "target_modules": self.config.lora_target_modules,
                "ref_policy_strategy": "peft.disable_adapter() (zero extra VRAM)",
                "logprob_kernel": "fused -F.cross_entropy (OOM-safe for 151k vocab)",
            },
            "rlvr_hparams": {
                "num_steps": self.config.num_steps,
                "group_size": self.config.group_size,
                "tasks_per_step": self.config.tasks_per_step,
                "learning_rate": self.config.learning_rate,
                "clip_eps_low": self.config.clip_eps_low,
                "clip_eps_high": self.config.clip_eps_high,
                "gspo_clip_eps": self.config.gspo_clip_eps,
                "kl_beta": self.config.kl_beta,
                "opd_outcome_weight": self.config.opd_outcome_weight,
                "dynamic_sampling": self.config.dynamic_sampling,
                "max_staleness": self.config.max_staleness,
                "overlong_threshold": self.config.overlong_threshold,
                "overlong_max_len": self.config.overlong_max_len,
            },
            "sandbox_backend": self.config.sandbox_backend,
            "output_dir": self.config.output_dir,
            "gpu_dependencies_installed": deps,
            "ready_for_cuda_training": all(deps.values()),
        }

    def setup(self) -> None:
        """Lazily load model(s), tokenizer, LoRA adapters, and AdamW across 1-2 GPUs."""
        torch = _require_torch()
        try:
            from peft import LoraConfig, TaskType, get_peft_model  # type: ignore[import-not-found]
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Missing transformers or peft. Install GPU extras with `pip install -e '.[gpu]'`."
            ) from exc

        torch.manual_seed(self.config.seed)
        random.seed(self.config.seed)

        self.num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.device = "cuda:0" if self.num_gpus >= 1 else "cpu"
        self.aux_device = "cuda:1" if (self.num_gpus >= 2 and self.config.dual_gpu_disaggregated) else self.device
        dtype = torch.bfloat16 if (self.config.bf16 and self.num_gpus >= 1) else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        # 1. Trainer Policy on cuda:0
        base_model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(self.device)
        if self.config.gradient_checkpointing:
            base_model.gradient_checkpointing_enable()
            base_model.enable_input_require_grads()
            base_model.config.use_cache = False

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.lora_target_modules,
            bias="none",
        )
        self.model = get_peft_model(base_model, lora_cfg)
        self.model.train()

        # 2. Auxiliary GPU (cuda:1 on 2x 4090D):
        #    - OPD: Frozen 7B Teacher on cuda:1
        #    - GRPO/DAPO/GSPO: Dedicated fast Rollout Replica on cuda:1
        if self.config.algorithm == RLAlgorithmName.OPD and self.config.teacher_model_name:
            self.teacher_model = AutoModelForCausalLM.from_pretrained(
                self.config.teacher_model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(self.aux_device)
            self.teacher_model.eval()
            for p in self.teacher_model.parameters():
                p.requires_grad_(False)
        elif self.num_gpus >= 2 and self.config.dual_gpu_disaggregated:
            rollout_base = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(self.aux_device)
            rollout_base.config.use_cache = True
            self.rollout_model = get_peft_model(rollout_base, lora_cfg)
            self.rollout_model.eval()
            for p in self.rollout_model.parameters():
                p.requires_grad_(False)
            self.sync_rollout_weights()

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def sync_rollout_weights(self) -> None:
        """Copy LoRA adapter weights from Trainer (cuda:0) -> Rollout Replica (cuda:1)."""
        if self.rollout_model is None or self.model is None:
            return
        torch = _require_torch()
        with torch.no_grad():
            src_state = {
                k: v.detach().to(self.aux_device, non_blocking=True)
                for k, v in self.model.state_dict().items()
                if "lora_" in k
            }
            self.rollout_model.load_state_dict(src_state, strict=False)
        self.rollout_policy_version = self.policy_version

    def compute_token_logprobs(
        self,
        model: Any,
        input_ids: Any,
        attention_mask: Any,
    ) -> Any:
        """OOM-safe shifted per-token log-probabilities via fused -F.cross_entropy.

        Avoids materializing (B, T, 151665) float32 log_softmax tensors in autograd.
        """
        import torch.nn.functional as F  # type: ignore[import-not-found]

        position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        logits = outputs.logits[:, :-1, :].contiguous()
        targets = input_ids[:, 1:].contiguous()
        bsz, seq_len, vocab = logits.shape
        nll = F.cross_entropy(
            logits.view(bsz * seq_len, vocab),
            targets.view(bsz * seq_len),
            reduction="none",
        )
        return (-nll).view(bsz, seq_len)

    @staticmethod
    def _set_use_cache(model: Any, enabled: bool) -> None:
        for obj in (model, getattr(model, "base_model", None), getattr(getattr(model, "base_model", None), "model", None)):
            if obj is not None and hasattr(obj, "config"):
                obj.config.use_cache = enabled

    def _active_gen_model(self) -> tuple[Any, str, bool]:
        """Return (model_for_generation, device, needs_toggle_train)."""
        if self.rollout_model is not None:
            return self.rollout_model, self.aux_device, False
        return self.model, self.device, True

    def _verify_completion_in_sandbox(
        self,
        task: TaskSpec,
        completion_text: str,
        completion_tokens: int,
    ) -> tuple[RewardBreakdown, str, bool]:
        """Execute generated code/SQL in an isolated LocalSandbox and verify."""
        from sandbox_rlvr.envs.verifiers import CodeVerifier, SQLVerifier
        from sandbox_rlvr.sandbox import LocalSandbox

        payload, fmt_valid = extract_code_or_sql(completion_text, task.domain)
        use_overlong = self.config.algorithm in (
            RLAlgorithmName.DAPO,
            RLAlgorithmName.GSPO,
            RLAlgorithmName.OPD,
        )
        overlong_thresh = self.config.overlong_threshold if use_overlong else 10**6
        overlong_max = self.config.overlong_max_len if use_overlong else 10**6

        sb_cfg = SandboxConfig(
            backend="local",
            timeout_seconds=self.config.timeout_seconds,
            max_output_chars=8000,
        )
        sb = LocalSandbox(sb_cfg)
        sb.create()
        security_violation = False
        try:
            if task.domain == TaskDomain.CODING:
                for fname, content in task.starter_files.items():
                    sb.write_file(fname, content)
                if any(tok in payload for tok in ("os.environ", "subprocess", "socket.")):
                    security_violation = True
                reward = CodeVerifier().verify(
                    task,
                    sb,
                    submitted_code=payload,
                    format_valid=fmt_valid,
                    total_tokens=completion_tokens,
                    security_violation=security_violation,
                    overlong_threshold=overlong_thresh,
                    overlong_max_len=overlong_max,
                )
            else:
                reward = SQLVerifier().verify(
                    task,
                    sb,
                    payload,
                    format_valid=fmt_valid,
                    total_tokens=completion_tokens,
                    security_violation=security_violation,
                    overlong_threshold=overlong_thresh,
                    overlong_max_len=overlong_max,
                )
        finally:
            sb.destroy()

        return reward, payload, fmt_valid

    def _format_prompt(self, task: TaskSpec) -> str:
        messages = build_task_messages(task)
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def rollout_and_verify_batch(
        self,
        tasks: list[TaskSpec],
        group_size: int | None = None,
    ) -> dict[str, Any]:
        """Generate G completions per task and verify all in parallel LocalSandboxes."""
        torch = _require_torch()
        G = group_size or self.config.group_size
        gen_model, gen_device, toggle_train = self._active_gen_model()

        prompts = [self._format_prompt(t) for t in tasks]
        repeated_prompts: list[str] = []
        repeated_tasks: list[TaskSpec] = []
        for task, prompt in zip(tasks, prompts):
            for _ in range(G):
                repeated_prompts.append(prompt)
                repeated_tasks.append(task)

        self.tokenizer.padding_side = "left"
        enc = self.tokenizer(
            repeated_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
        )
        prompt_len = enc["input_ids"].shape[1]

        t0 = time.perf_counter()
        if toggle_train:
            gen_model.eval()
            self._set_use_cache(gen_model, True)

        # Generate in sub-batches to prevent KV cache OOM
        gen_chunk = max(4, min(16, len(repeated_prompts)))
        all_full_ids: list[Any] = []
        all_comp_texts: list[str] = []
        all_comp_lens: list[int] = []
        with torch.no_grad():
            for start in range(0, len(repeated_prompts), gen_chunk):
                sub_ids = enc["input_ids"][start : start + gen_chunk].to(gen_device)
                sub_mask = enc["attention_mask"][start : start + gen_chunk].to(gen_device)
                out_ids = gen_model.generate(
                    input_ids=sub_ids,
                    attention_mask=sub_mask,
                    max_new_tokens=self.config.max_new_tokens,
                    do_sample=True,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )
                for row in out_ids:
                    comp_ids = row[prompt_len:]
                    # Count non-pad completion tokens
                    non_pad = int((comp_ids != self.tokenizer.pad_token_id).sum().item())
                    all_full_ids.append(row.detach().cpu())
                    all_comp_lens.append(max(1, non_pad))
                    all_comp_texts.append(
                        self.tokenizer.decode(comp_ids, skip_special_tokens=True)
                    )

        if toggle_train:
            self._set_use_cache(gen_model, False)
            gen_model.train()

        gen_sec = time.perf_counter() - t0

        # Verify all completions concurrently in isolated LocalSandboxes
        t_sb = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.config.sandbox_workers) as pool:
            futures = [
                pool.submit(self._verify_completion_in_sandbox, task, txt, clen)
                for task, txt, clen in zip(repeated_tasks, all_comp_texts, all_comp_lens)
            ]
            ver_results = [f.result() for f in futures]
        sandbox_ms = (time.perf_counter() - t_sb) * 1000.0 / max(1, len(ver_results))

        rewards = [r[0] for r in ver_results]

        # Group-relative advantages & DAPO dynamic sampling stats
        total_groups = len(tasks)
        zero_var_groups = 0
        kept_indices: list[int] = []
        advantages_all: list[float] = [0.0] * len(rewards)

        for g_idx in range(total_groups):
            base = g_idx * G
            grp_r = [rewards[base + j].total_reward for j in range(G)]
            mean_r = sum(grp_r) / G
            var_r = sum((x - mean_r) ** 2 for x in grp_r) / G
            std_r = var_r ** 0.5
            is_zv = std_r < 1e-6
            if is_zv:
                zero_var_groups += 1
            for j in range(G):
                advantages_all[base + j] = 0.0 if is_zv else (grp_r[j] - mean_r) / (std_r + 1e-6)
            if (
                self.config.algorithm in (RLAlgorithmName.DAPO, RLAlgorithmName.GSPO)
                and self.config.dynamic_sampling
                and is_zv
            ):
                continue
            kept_indices.extend(range(base, base + G))

        # Keep full batch as fallback if every single group was zero-variance (OPD still learns!)
        if not kept_indices:
            kept_indices = list(range(len(rewards)))

        # Pad kept sequences to uniform length
        pad_id = int(self.tokenizer.pad_token_id)
        max_len = max(all_full_ids[i].numel() for i in kept_indices)
        batch_input_ids = torch.full((len(kept_indices), max_len), pad_id, dtype=torch.long)
        batch_attn_mask = torch.zeros((len(kept_indices), max_len), dtype=torch.long)
        batch_comp_mask = torch.zeros((len(kept_indices), max_len - 1), dtype=torch.float32)

        for row_i, orig_i in enumerate(kept_indices):
            seq = all_full_ids[orig_i]
            L = seq.numel()
            batch_input_ids[row_i, :L] = seq
            # Respect left padding in prompt and right padding after completion
            non_pad_mask = (seq != pad_id).long()
            batch_attn_mask[row_i, :L] = non_pad_mask
            # Completion starts at token index prompt_len -> shifted index prompt_len - 1
            comp_start = max(0, prompt_len - 1)
            comp_end = min(max_len - 1, L - 1)
            if comp_end > comp_start:
                target_non_pad = (seq[comp_start + 1 : comp_end + 1] != pad_id).float()
                batch_comp_mask[row_i, comp_start:comp_end] = target_non_pad

        batch_adv = torch.tensor([advantages_all[i] for i in kept_indices], dtype=torch.float32)

        # Compute old_logprobs on generation model (in micro-batches)
        old_lp_chunks: list[Any] = []
        mb = max(1, self.config.micro_batch_size)
        with torch.no_grad():
            for s in range(0, len(kept_indices), mb):
                sub_ids = batch_input_ids[s : s + mb].to(gen_device)
                sub_am = batch_attn_mask[s : s + mb].to(gen_device)
                lp = self.compute_token_logprobs(gen_model, sub_ids, sub_am)
                old_lp_chunks.append(lp.detach().cpu())
        batch_old_lp = torch.cat(old_lp_chunks, dim=0)

        # Compute teacher_logprobs on aux_device (cuda:1) if OPD
        batch_teacher_lp = None
        if self.teacher_model is not None:
            t_chunks: list[Any] = []
            with torch.no_grad():
                for s in range(0, len(kept_indices), mb):
                    sub_ids = batch_input_ids[s : s + mb].to(self.aux_device)
                    sub_am = batch_attn_mask[s : s + mb].to(self.aux_device)
                    tlp = self.compute_token_logprobs(self.teacher_model, sub_ids, sub_am)
                    t_chunks.append(tlp.detach().cpu())
            batch_teacher_lp = torch.cat(t_chunks, dim=0)

        coding_passes = [r.passed for t, r in zip(repeated_tasks, rewards) if t.domain == TaskDomain.CODING]
        sql_passes = [r.passed for t, r in zip(repeated_tasks, rewards) if t.domain == TaskDomain.SQL]

        return {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attn_mask,
            "completion_mask": batch_comp_mask,
            "old_logprobs": batch_old_lp,
            "teacher_logprobs": batch_teacher_lp,
            "advantages": batch_adv,
            "stats": {
                "mean_reward": sum(r.total_reward for r in rewards) / max(1, len(rewards)),
                "pass_rate": sum(1.0 for r in rewards if r.passed) / max(1, len(rewards)),
                "coding_pass_rate": sum(1.0 for p in coding_passes if p) / max(1, len(coding_passes))
                if coding_passes
                else 0.0,
                "sql_pass_rate": sum(1.0 for p in sql_passes if p) / max(1, len(sql_passes))
                if sql_passes
                else 0.0,
                "zero_var_group_ratio": zero_var_groups / max(1, total_groups),
                "active_group_ratio": (
                    1.0
                    if self.config.algorithm == RLAlgorithmName.OPD
                    else (total_groups - zero_var_groups) / max(1, total_groups)
                ),
                "avg_tokens": sum(all_comp_lens) / max(1, len(all_comp_lens)),
                "avg_sandbox_ms": sandbox_ms,
                "gen_seconds": gen_sec,
                "kept_trajectories": len(kept_indices),
                "total_trajectories": len(rewards),
            },
        }

    def train_step(
        self,
        input_ids: Any,
        attention_mask: Any,
        completion_mask: Any,
        old_logprobs: Any,
        advantages: Any,
        teacher_logprobs: Any | None = None,
    ) -> dict[str, float]:
        """Run one OOM-safe micro-batched RLVR gradient update step on cuda:0."""
        torch = _require_torch()
        if self.model is None or self.optimizer is None:
            raise RuntimeError("Call trainer.setup() before trainer.train_step().")

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        total_bs = int(input_ids.shape[0])
        mb = max(1, min(self.config.micro_batch_size, total_bs))

        agg_loss = 0.0
        agg_kl = 0.0
        agg_clip = 0.0
        agg_ratio_std = 0.0
        n_chunks = 0

        for s in range(0, total_bs, mb):
            e = min(total_bs, s + mb)
            weight = (e - s) / float(total_bs)

            sub_ids = input_ids[s:e].to(self.device)
            sub_am = attention_mask[s:e].to(self.device)
            sub_cm = completion_mask[s:e].to(self.device)
            sub_old = old_logprobs[s:e].to(self.device)
            sub_adv = advantages[s:e].to(self.device)
            sub_teacher = teacher_logprobs[s:e].to(self.device) if teacher_logprobs is not None else None

            current_logp = self.compute_token_logprobs(self.model, sub_ids, sub_am)

            with torch.no_grad():
                with self.model.disable_adapter():
                    ref_logp = self.compute_token_logprobs(self.model, sub_ids, sub_am)

                if sub_teacher is None and self.teacher_model is not None:
                    t_ids = sub_ids.to(self.aux_device)
                    t_am = sub_am.to(self.aux_device)
                    sub_teacher = self.compute_token_logprobs(self.teacher_model, t_ids, t_am).to(self.device)

            chunk_loss, chunk_metrics = compute_torch_rlvr_loss(
                algorithm=self.config.algorithm,
                logp=current_logp,
                old_logp=sub_old,
                ref_logp=ref_logp,
                advantages=sub_adv,
                mask=sub_cm,
                config=self.config,
                teacher_logp=sub_teacher,
            )

            (chunk_loss * weight).backward()
            agg_loss += chunk_metrics["loss"] * weight
            agg_kl += chunk_metrics["mean_kl"] * weight
            agg_clip += chunk_metrics["clip_fraction"] * weight
            agg_ratio_std += chunk_metrics["mean_ratio_std"] * weight
            n_chunks += 1

        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            self.config.max_grad_norm,
        )
        self.optimizer.step()
        self.global_step += 1
        self.policy_version += 1

        if self.rollout_model is not None and (self.global_step % max(1, self.config.rollout_sync_interval) == 0):
            self.sync_rollout_weights()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "step": float(self.global_step),
            "loss": agg_loss,
            "mean_kl": agg_kl,
            "clip_fraction": agg_clip,
            "mean_ratio_std": agg_ratio_std,
            "grad_norm": float(grad_norm.item()) if hasattr(grad_norm, "item") else float(grad_norm),
            "micro_batches": float(n_chunks),
        }

    def evaluate_tasks(self, tasks: list[TaskSpec], use_base_model: bool = False) -> dict[str, Any]:
        """Greedy Pass@1 evaluation on all given tasks inside real LocalSandboxes."""
        torch = _require_torch()
        eval_model, eval_device, toggle_train = self._active_gen_model()
        if use_base_model:
            eval_model = self.model
            eval_device = self.device
            toggle_train = True

        prompts = [self._format_prompt(t) for t in tasks]
        self.tokenizer.padding_side = "left"

        if toggle_train:
            eval_model.eval()
            self._set_use_cache(eval_model, True)

        comp_texts: list[str] = []
        comp_lens: list[int] = []
        chunk = 8
        ctx = eval_model.disable_adapter() if (use_base_model and hasattr(eval_model, "disable_adapter")) else None

        with torch.no_grad():
            if ctx is not None:
                ctx.__enter__()
            try:
                for start in range(0, len(prompts), chunk):
                    enc = self.tokenizer(
                        prompts[start : start + chunk],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1536,
                    )
                    prompt_len = enc["input_ids"].shape[1]
                    out = eval_model.generate(
                        input_ids=enc["input_ids"].to(eval_device),
                        attention_mask=enc["attention_mask"].to(eval_device),
                        max_new_tokens=self.config.max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )
                    for row in out:
                        comp = row[prompt_len:]
                        non_pad = int((comp != self.tokenizer.pad_token_id).sum().item())
                        comp_lens.append(max(1, non_pad))
                        comp_texts.append(self.tokenizer.decode(comp, skip_special_tokens=True))
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)

        if toggle_train:
            self._set_use_cache(eval_model, False)
            eval_model.train()

        with ThreadPoolExecutor(max_workers=self.config.sandbox_workers) as pool:
            futs = [
                pool.submit(self._verify_completion_in_sandbox, t, txt, clen)
                for t, txt, clen in zip(tasks, comp_texts, comp_lens)
            ]
            results = [f.result() for f in futs]

        per_task: list[dict[str, Any]] = []
        coding_pass = 0
        coding_total = 0
        sql_pass = 0
        sql_total = 0
        for task, (rew, _, fmt_ok), clen in zip(tasks, results, comp_lens):
            if task.domain == TaskDomain.CODING:
                coding_total += 1
                coding_pass += int(rew.passed)
            else:
                sql_total += 1
                sql_pass += int(rew.passed)
            per_task.append(
                {
                    "task_id": task.task_id,
                    "domain": task.domain.value,
                    "passed": rew.passed,
                    "pass_rate": rew.pass_rate,
                    "reward": round(rew.total_reward, 4),
                    "format_valid": fmt_ok,
                    "tokens": clen,
                    "details": rew.verifier_details[:200],
                }
            )

        total_pass = coding_pass + sql_pass
        return {
            "pass_at_1": total_pass / max(1, len(tasks)),
            "coding_pass_at_1": coding_pass / max(1, coding_total),
            "sql_pass_at_1": sql_pass / max(1, sql_total),
            "mean_reward": sum(r[0].total_reward for r in results) / max(1, len(results)),
            "avg_tokens": sum(comp_lens) / max(1, len(comp_lens)),
            "passed_count": total_pass,
            "total_tasks": len(tasks),
            "per_task": per_task,
        }

    def run_training(
        self,
        train_tasks: list[TaskSpec],
        eval_tasks: list[TaskSpec],
    ) -> dict[str, Any]:
        """Run full end-to-end RLVR training with JSONL logging and before/after eval."""
        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = out_dir / "train_metrics.jsonl"

        rng = random.Random(self.config.seed)
        history: list[dict[str, Any]] = []
        t_start = time.perf_counter()

        print(
            f"[{self.config.algorithm.value.upper()}] Training start: "
            f"steps={self.config.num_steps}, tasks_per_step={self.config.tasks_per_step}, "
            f"G={self.config.group_size}, device={self.device}, aux_device={self.aux_device}",
            flush=True,
        )

        for step in range(1, self.config.num_steps + 1):
            step_t0 = time.perf_counter()
            if len(train_tasks) >= self.config.tasks_per_step:
                batch_tasks = rng.sample(train_tasks, k=self.config.tasks_per_step)
            else:
                batch_tasks = [rng.choice(train_tasks) for _ in range(self.config.tasks_per_step)]

            rollout = self.rollout_and_verify_batch(batch_tasks, group_size=self.config.group_size)
            train_metrics = self.train_step(
                input_ids=rollout["input_ids"],
                attention_mask=rollout["attention_mask"],
                completion_mask=rollout["completion_mask"],
                old_logprobs=rollout["old_logprobs"],
                advantages=rollout["advantages"],
                teacher_logprobs=rollout["teacher_logprobs"],
            )

            record = {
                "step": step,
                "algorithm": self.config.algorithm.value,
                "step_seconds": round(time.perf_counter() - step_t0, 2),
                **rollout["stats"],
                **train_metrics,
            }
            history.append(record)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(
                f"  step {step:02d}/{self.config.num_steps} | "
                f"pass={record['pass_rate']*100:5.1f}% "
                f"(code={record['coding_pass_rate']*100:4.0f}%, sql={record['sql_pass_rate']*100:4.0f}%) | "
                f"rew={record['mean_reward']:+.3f} | loss={record['loss']:+.4f} | "
                f"kl={record['mean_kl']:.4f} | zv={record['zero_var_group_ratio']*100:4.0f}% | "
                f"tok={record['avg_tokens']:.0f} | {record['step_seconds']:.1f}s",
                flush=True,
            )

            if self.config.save_every > 0 and (step % self.config.save_every == 0):
                self.save_checkpoint(tag=f"step_{step}")

        final_eval = self.evaluate_tasks(eval_tasks, use_base_model=False)
        ckpt_path = self.save_checkpoint(tag="final")
        elapsed = time.perf_counter() - t_start

        summary = {
            "algorithm": self.config.algorithm.value,
            "model_name": self.config.model_name,
            "teacher_model_name": self.config.teacher_model_name if self.config.algorithm == RLAlgorithmName.OPD else None,
            "num_gpus": self.num_gpus,
            "dual_gpu_disaggregated": self.config.dual_gpu_disaggregated and self.num_gpus >= 2,
            "num_steps": self.config.num_steps,
            "elapsed_seconds": round(elapsed, 2),
            "checkpoint": str(ckpt_path),
            "final_eval": final_eval,
            "train_summary": {
                "avg_zero_var_group_ratio": sum(h["zero_var_group_ratio"] for h in history) / max(1, len(history)),
                "avg_active_group_ratio": sum(h["active_group_ratio"] for h in history) / max(1, len(history)),
                "avg_kl": sum(h["mean_kl"] for h in history) / max(1, len(history)),
                "avg_clip_fraction": sum(h["clip_fraction"] for h in history) / max(1, len(history)),
                "avg_ratio_std": sum(h["mean_ratio_std"] for h in history) / max(1, len(history)),
                "avg_train_tokens": sum(h["avg_tokens"] for h in history) / max(1, len(history)),
                "avg_sandbox_ms": sum(h["avg_sandbox_ms"] for h in history) / max(1, len(history)),
            },
        }
        (out_dir / "eval_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return summary

    def save_checkpoint(self, tag: str | None = None) -> Path:
        """Save LoRA adapter weights and tokenizer to output_dir."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Cannot save checkpoint before setup().")
        out = Path(self.config.output_dir) / (tag or f"step_{self.global_step}")
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out)
        self.tokenizer.save_pretrained(out)
        return out

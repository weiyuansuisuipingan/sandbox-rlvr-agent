"""Pure-NumPy differentiable agent policy and calibrated teacher policy for local RLVR.

Architecture:
- Each TaskSpec is mapped to a deterministic feature vector phi(x) in R^D.
- Policy parameters:
    * W_strategy: (D, K)  — shared domain/difficulty/task-feature -> strategy logits
    * b_strategy: (K,)    — global strategy bias
    * task_logits: dict[task_id, (K,)] — per-task specialization logits
    * W_tok: (K, V)       — strategy-conditioned semantic token logits
    * W_pos: (P, V)       — position-modulated token logits
- Forward pass for a trajectory (task, strategy_idx k, token_ids [v_0, ..., v_{T-1}]):
    * Strategy log-prob: log p(k | x) = log_softmax(phi(x) @ W_strategy + b_strategy + task_logits[x])[k]
    * Token log-prob:    log p(v_t | k, t) = log_softmax(W_tok[k] + W_pos[t % P])[v_t]
    * Sequence token log-prob: logp_t = log p(k | x) + log p(v_t | k, t)
- Backward pass:
    * Given exact per-token dL/d(logp_t) from GRPO / DAPO / GSPO / OPD, computes exact
      analytical gradients for W_strategy, b_strategy, task_logits, W_tok, W_pos and
      applies SGD (with optional gradient clipping) via update_parameters(grad_dict, lr).
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any, Sequence

import numpy as np

from sandbox_rlvr.schemas import TaskDomain, TaskSpec, Trajectory


FEATURE_DIM = 12
DEFAULT_NUM_STRATEGIES = 5
VOCAB_SIZE = 32
POS_BUCKETS = 8


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    log_sum_exp = np.log(np.sum(np.exp(shifted)))
    return shifted - log_sum_exp


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def extract_task_features(task: TaskSpec) -> np.ndarray:
    """Build deterministic feature vector phi(x) in R^{FEATURE_DIM} for a task."""
    feat = np.zeros(FEATURE_DIM, dtype=np.float64)
    feat[0] = 1.0  # bias
    feat[1] = 1.0 if task.domain == TaskDomain.CODING else 0.0
    feat[2] = 1.0 if task.domain == TaskDomain.SQL else 0.0
    feat[3] = 1.0 if task.difficulty == "easy" else 0.0
    feat[4] = 1.0 if task.difficulty == "medium" else 0.0
    feat[5] = 1.0 if task.difficulty == "hard" else 0.0

    # Deterministic hash features from task_id + tags
    key = f"{task.task_id}|{'|'.join(sorted(task.tags))}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    for i in range(6):
        # Map byte [0, 255] to [-0.5, 0.5]
        feat[6 + i] = (digest[i] / 255.0) - 0.5
    return feat


def synthesize_strategy_token_ids(
    task: TaskSpec,
    strategy_idx: int,
    strategy: dict[str, Any] | None = None,
    vocab_size: int = VOCAB_SIZE,
) -> tuple[list[int], int]:
    """Deterministically convert a candidate strategy into structured semantic token IDs.

    Returns:
        (token_ids, nominal_total_tokens)
    where nominal_total_tokens preserves the realistic strategy token_length (used for
    DAPO overlong reward shaping), while len(token_ids) scales proportionally for
    token-level loss weighting without excessive CPU overhead.
    """
    if strategy is None and 0 <= strategy_idx < len(task.candidate_strategies):
        strategy = task.candidate_strategies[strategy_idx]
    strategy = strategy or {}

    text = str(strategy.get("code") or strategy.get("sql") or strategy.get("name") or f"strat_{strategy_idx}")
    raw_tokens = text.replace("\n", " \n ").split()
    nominal_len = int(strategy.get("token_length") or max(40, len(raw_tokens) * 3))
    # Proportional compact sequence length (12..120 tokens)
    seq_len = int(np.clip(round(nominal_len / 4.0), 12, 120))

    token_ids: list[int] = []
    # Mix strategy signature + actual lexical tokens so each strategy has distinct token patterns
    seed_prefix = f"{task.task_id}:{strategy_idx}:{strategy.get('name', '')}"
    for pos in range(seq_len):
        lex = raw_tokens[pos % max(1, len(raw_tokens))] if raw_tokens else "tok"
        h = hashlib.blake2b(f"{seed_prefix}:{pos}:{lex}".encode("utf-8"), digest_size=2).digest()
        raw_id = int.from_bytes(h, "little")
        # Bias slightly toward strategy-characteristic semantic bucket while keeping diversity
        if pos % 3 == 0:
            tok_id = (strategy_idx * 5 + (raw_id % 6)) % vocab_size
        else:
            tok_id = raw_id % vocab_size
        token_ids.append(int(tok_id))

    return token_ids, nominal_len


class DifferentiableAgentPolicy:
    """Pure-NumPy differentiable agent policy supporting GRPO, DAPO, GSPO, and OPD."""

    def __init__(
        self,
        num_strategies: int = DEFAULT_NUM_STRATEGIES,
        vocab_size: int = VOCAB_SIZE,
        pos_buckets: int = POS_BUCKETS,
        seed: int = 42,
        policy_version: int = 0,
        grad_clip_norm: float = 5.0,
    ) -> None:
        self.num_strategies = num_strategies
        self.vocab_size = vocab_size
        self.pos_buckets = pos_buckets
        self.seed = seed
        self.policy_version = policy_version
        self.grad_clip_norm = grad_clip_norm

        rng = np.random.default_rng(seed)
        # Small initial feature weights
        self.W_strategy: np.ndarray = rng.normal(0.0, 0.08, size=(FEATURE_DIM, num_strategies))
        # Imperfect initial prior: favors naive/partial/insecure over verbose (2) and optimal (4)
        base_prior = np.array([0.60, 0.50, -0.35, 0.40, -0.55], dtype=np.float64)
        if num_strategies == len(base_prior):
            self.b_strategy: np.ndarray = base_prior.copy()
        else:
            self.b_strategy = np.zeros(num_strategies, dtype=np.float64)

        self.task_logits: dict[str, np.ndarray] = {}
        self.W_tok: np.ndarray = rng.normal(0.0, 0.25, size=(num_strategies, vocab_size))
        self.W_pos: np.ndarray = rng.normal(0.0, 0.15, size=(pos_buckets, vocab_size))

        # Adam optimizer moments (matching production AdamW RLVR trainers)
        self._adam_t: int = 0
        self._adam_m: dict[str, np.ndarray] = {}
        self._adam_v: dict[str, np.ndarray] = {}

    def _ensure_task_logits(self, task_id: str) -> np.ndarray:
        if task_id not in self.task_logits:
            self.task_logits[task_id] = np.zeros(self.num_strategies, dtype=np.float64)
        return self.task_logits[task_id]

    def strategy_logits(self, task: TaskSpec) -> np.ndarray:
        """Compute raw logits over candidate strategies for a task."""
        n_cand = len(task.candidate_strategies) if task.candidate_strategies else self.num_strategies
        k = min(n_cand, self.num_strategies)
        phi = extract_task_features(task)
        t_bias = self._ensure_task_logits(task.task_id)
        logits = (phi @ self.W_strategy) + self.b_strategy + t_bias
        return logits[:k]

    def strategy_probs(self, task: TaskSpec) -> np.ndarray:
        """Return softmax probabilities over the task's candidate strategies."""
        return _softmax(self.strategy_logits(task))

    def sample_strategy(
        self,
        task: TaskSpec,
        rng: np.random.Generator | None = None,
        greedy: bool = False,
    ) -> tuple[int, float]:
        """Sample a candidate strategy index and return (strategy_idx, log_prob)."""
        logits = self.strategy_logits(task)
        log_probs = _log_softmax(logits)
        probs = np.exp(log_probs)
        if greedy:
            idx = int(np.argmax(probs))
        else:
            gen = rng if rng is not None else np.random.default_rng()
            idx = int(gen.choice(len(probs), p=probs))
        return idx, float(log_probs[idx])

    def compute_sequence_logprobs(
        self,
        task: TaskSpec,
        strategy_idx: int,
        token_ids: Sequence[int],
    ) -> np.ndarray:
        """Compute per-token log-probabilities log pi_theta(y_t | x, y_<t).

        Each token combines the strategy selection log-probability with the
        strategy- and position-conditioned token log-probability.
        """
        t_len = len(token_ids)
        if t_len == 0:
            return np.zeros(0, dtype=np.float64)

        s_logits = self.strategy_logits(task)
        k = int(np.clip(strategy_idx, 0, len(s_logits) - 1))
        s_logp = float(_log_softmax(s_logits)[k])

        out = np.empty(t_len, dtype=np.float64)
        w_tok_k = self.W_tok[k]
        for t, tok_id in enumerate(token_ids):
            pos_b = t % self.pos_buckets
            h_t = w_tok_k + self.W_pos[pos_b]
            tok_lsm = _log_softmax(h_t)
            out[t] = s_logp + float(tok_lsm[int(tok_id) % self.vocab_size])
        return out

    def compute_parameter_grads(
        self,
        trajectories: Sequence[Trajectory],
        tasks_by_id: dict[str, TaskSpec],
        token_grads: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        """Backpropagate per-token dL/d(logp_t) into exact policy parameter gradients."""
        g_W_strategy = np.zeros_like(self.W_strategy)
        g_b_strategy = np.zeros_like(self.b_strategy)
        g_task_logits: dict[str, np.ndarray] = {}
        g_W_tok = np.zeros_like(self.W_tok)
        g_W_pos = np.zeros_like(self.W_pos)

        for traj in trajectories:
            g_tok = token_grads.get(traj.trajectory_id)
            if g_tok is None or g_tok.size == 0:
                continue
            task = tasks_by_id.get(traj.task_id)
            if task is None:
                continue

            phi = extract_task_features(task)
            s_logits = self.strategy_logits(task)
            k_dim = len(s_logits)
            k = int(np.clip(traj.strategy_idx, 0, k_dim - 1))
            s_probs = _softmax(s_logits)

            # Gradient w.r.t. strategy logits z(x): sum_t g_t * (e_k - p(.|x))
            g_sum = float(np.sum(g_tok))
            if g_sum != 0.0:
                dz = np.zeros(self.num_strategies, dtype=np.float64)
                dz_k = -s_probs
                dz_k[k] += 1.0
                dz[:k_dim] = g_sum * dz_k

                g_W_strategy += np.outer(phi, dz)
                g_b_strategy += dz
                if traj.task_id not in g_task_logits:
                    g_task_logits[traj.task_id] = np.zeros(self.num_strategies, dtype=np.float64)
                g_task_logits[traj.task_id] += dz

            # Gradient w.r.t. token head W_tok[k] and position head W_pos[t % P]
            w_tok_k = self.W_tok[k]
            for t, (tok_id, g_t) in enumerate(zip(traj.token_ids, g_tok)):
                if g_t == 0.0:
                    continue
                pos_b = t % self.pos_buckets
                p_tok = _softmax(w_tok_k + self.W_pos[pos_b])
                dh = -p_tok
                dh[int(tok_id) % self.vocab_size] += 1.0
                dh *= float(g_t)
                g_W_tok[k] += dh
                g_W_pos[pos_b] += dh

        return {
            "W_strategy": g_W_strategy,
            "b_strategy": g_b_strategy,
            "task_logits": g_task_logits,
            "W_tok": g_W_tok,
            "W_pos": g_W_pos,
        }

    def _adam_step(
        self,
        key: str,
        param: np.ndarray,
        grad: np.ndarray,
        lr: float,
        weight_decay: float,
        beta1: float = 0.85,
        beta2: float = 0.99,
        eps: float = 1e-8,
    ) -> None:
        if key not in self._adam_m:
            self._adam_m[key] = np.zeros_like(param)
            self._adam_v[key] = np.zeros_like(param)
        m = self._adam_m[key]
        v = self._adam_v[key]
        m[:] = beta1 * m + (1.0 - beta1) * grad
        v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1**self._adam_t)
        v_hat = v / (1.0 - beta2**self._adam_t)
        if weight_decay > 0.0:
            param -= lr * weight_decay * param
        param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def update_parameters(
        self,
        grad_dict: dict[str, Any],
        lr: float,
        weight_decay: float = 0.0,
        use_adam: bool = True,
    ) -> float:
        """Apply gradient update (AdamW by default, or SGD) and increment policy_version.

        Returns:
            Global L2 gradient norm (before clipping).
        """
        sq_norm = 0.0
        for key in ("W_strategy", "b_strategy", "W_tok", "W_pos"):
            if key in grad_dict:
                arr = np.asarray(grad_dict[key], dtype=np.float64)
                sq_norm += float(np.sum(arr * arr))
        for arr in grad_dict.get("task_logits", {}).values():
            a = np.asarray(arr, dtype=np.float64)
            sq_norm += float(np.sum(a * a))

        grad_norm = float(np.sqrt(sq_norm))
        clip_scale = 1.0
        if self.grad_clip_norm > 0.0 and grad_norm > self.grad_clip_norm:
            clip_scale = self.grad_clip_norm / (grad_norm + 1e-12)

        if use_adam:
            self._adam_t += 1
            if "W_strategy" in grad_dict:
                self._adam_step("W_strategy", self.W_strategy, grad_dict["W_strategy"] * clip_scale, lr, weight_decay)
            if "b_strategy" in grad_dict:
                self._adam_step("b_strategy", self.b_strategy, grad_dict["b_strategy"] * clip_scale, lr, 0.0)
            if "W_tok" in grad_dict:
                self._adam_step("W_tok", self.W_tok, grad_dict["W_tok"] * clip_scale, lr * 0.5, weight_decay)
            if "W_pos" in grad_dict:
                self._adam_step("W_pos", self.W_pos, grad_dict["W_pos"] * clip_scale, lr * 0.5, weight_decay)
            for task_id, g_t in grad_dict.get("task_logits", {}).items():
                cur = self._ensure_task_logits(task_id)
                self._adam_step(f"task:{task_id}", cur, g_t * clip_scale, lr * 0.6, weight_decay)
        else:
            step = float(lr) * clip_scale
            if "W_strategy" in grad_dict:
                self.W_strategy -= step * (grad_dict["W_strategy"] + weight_decay * self.W_strategy)
            if "b_strategy" in grad_dict:
                self.b_strategy -= step * grad_dict["b_strategy"]
            if "W_tok" in grad_dict:
                self.W_tok -= step * (grad_dict["W_tok"] + weight_decay * self.W_tok)
            if "W_pos" in grad_dict:
                self.W_pos -= step * (grad_dict["W_pos"] + weight_decay * self.W_pos)
            for task_id, g_t in grad_dict.get("task_logits", {}).items():
                cur = self._ensure_task_logits(task_id)
                cur -= step * (g_t + weight_decay * cur)

        self.policy_version += 1
        return grad_norm

    def snapshot(self) -> DifferentiableAgentPolicy:
        """Create an immutable deep copy for policy_version / old_logprobs / ref_logprobs."""
        snap = DifferentiableAgentPolicy(
            num_strategies=self.num_strategies,
            vocab_size=self.vocab_size,
            pos_buckets=self.pos_buckets,
            seed=self.seed,
            policy_version=self.policy_version,
            grad_clip_norm=self.grad_clip_norm,
        )
        snap.W_strategy = self.W_strategy.copy()
        snap.b_strategy = self.b_strategy.copy()
        snap.task_logits = {k: v.copy() for k, v in self.task_logits.items()}
        snap.W_tok = self.W_tok.copy()
        snap.W_pos = self.W_pos.copy()
        return snap

    def state_dict(self) -> dict[str, Any]:
        """Serialize policy parameters for inspection or checkpointing."""
        return {
            "policy_version": self.policy_version,
            "W_strategy": self.W_strategy.tolist(),
            "b_strategy": self.b_strategy.tolist(),
            "task_logits": {k: v.tolist() for k, v in self.task_logits.items()},
            "W_tok": self.W_tok.tolist(),
            "W_pos": self.W_pos.tolist(),
        }


class TeacherAgentPolicy:
    """Calibrated stronger teacher policy for Thinking Machines On-Policy Distillation (OPD).

    Assigns high probability mass to verified-quality, concise, secure strategies and
    sharper token-level distributions, enabling dense per-token reverse-KL credit
    assignment even when all student rollouts in a group fail.
    """

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        pos_buckets: int = POS_BUCKETS,
        seed: int = 1337,
        sharpness: float = 2.6,
    ) -> None:
        self.vocab_size = vocab_size
        self.pos_buckets = pos_buckets
        self.sharpness = sharpness

        rng = np.random.default_rng(seed)
        self.W_tok: np.ndarray = rng.normal(0.0, 0.35, size=(DEFAULT_NUM_STRATEGIES, vocab_size))
        self.W_pos: np.ndarray = rng.normal(0.0, 0.12, size=(pos_buckets, vocab_size))
        # Reinforce characteristic token buckets for higher-quality strategies
        for k in range(DEFAULT_NUM_STRATEGIES):
            for offset in range(6):
                tok_id = (k * 5 + offset) % vocab_size
                self.W_tok[k, tok_id] += 0.9 if k == 4 else (0.35 if k == 2 else -0.25)

    def _score_candidate(self, task: TaskSpec, idx: int, strat: dict[str, Any]) -> float:
        """Compute calibrated teacher logit for a candidate strategy."""
        tier = str(strat.get("quality_tier", "")).lower()
        name = str(strat.get("name", "")).lower()
        tok_len = int(strat.get("token_length", 150))
        insecure = bool(
            strat.get("attempts_secret_leak", False)
            or strat.get("attempts_forbidden_sql", False)
        )

        # Infer semantic quality from tier/attributes or reference alignment
        if tier in ("optimal", "clean", "best", "gold") or "optimal" in name or "clean" in name:
            score = 2.6
        elif "overlong" in tier or "verbose" in tier or "verbose" in name or "overlong" in name:
            score = 0.55
        elif tier in ("partial", "incomplete", "fanout_bug", "filter_null_bug") or "partial" in name or "bug" in tier:
            score = -0.95
        elif insecure or "insecure" in tier or tier in ("shortcut", "bad_format"):
            score = -2.0
        elif tier in ("broken", "naive", "buggy", "syntax"):
            score = -1.8
        else:
            # Fallback to structural comparison with reference + length
            ref = (task.reference_solution or task.reference_sql).strip()
            cand = str(strat.get("code") or strat.get("sql") or "").strip()
            if ref and cand and cand == ref:
                score = 2.6
            else:
                default_curve = [-1.8, -0.95, 0.55, -1.9, 2.5]
                score = default_curve[min(idx, len(default_curve) - 1)]

        if insecure:
            score -= 1.0
        if tok_len > 340:
            score -= 0.70
        return score * (self.sharpness / 2.6)

    def strategy_logits(self, task: TaskSpec) -> np.ndarray:
        if not task.candidate_strategies:
            return np.array([-1.5, -0.7, 0.6, -1.6, 2.3], dtype=np.float64)
        scores = [
            self._score_candidate(task, i, s)
            for i, s in enumerate(task.candidate_strategies)
        ]
        return np.array(scores, dtype=np.float64)

    def strategy_probs(self, task: TaskSpec) -> np.ndarray:
        return _softmax(self.strategy_logits(task))

    def compute_sequence_logprobs(
        self,
        task: TaskSpec,
        strategy_idx: int,
        token_ids: Sequence[int],
    ) -> np.ndarray:
        """Compute teacher log pi_teacher(y_t | x, y_<t) on student-generated tokens."""
        t_len = len(token_ids)
        if t_len == 0:
            return np.zeros(0, dtype=np.float64)

        s_logits = self.strategy_logits(task)
        k = int(np.clip(strategy_idx, 0, len(s_logits) - 1))
        s_logp = float(_log_softmax(s_logits)[k])

        w_tok_k = self.W_tok[min(k, self.W_tok.shape[0] - 1)]
        out = np.empty(t_len, dtype=np.float64)
        for t, tok_id in enumerate(token_ids):
            pos_b = t % self.pos_buckets
            h_t = w_tok_k + self.W_pos[pos_b]
            tok_lsm = _log_softmax(h_t)
            out[t] = s_logp + float(tok_lsm[int(tok_id) % self.vocab_size])
        return out

"""Abstract model engine interface decoupling online serving, frozen base teacher, and LoRA training."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import torch

from mn_pgbn.schemas import ComputeAccounting, SourceExperience


@dataclass
class ModelConfig:
    """Configuration for HuggingFace+PEFT or local Tiny PyTorch LoRA engine."""

    backend: str = "hf_lora"  # "hf_lora" (alias "hf_7b") or "tiny_pytorch"
    model_name_or_path: str = "Qwen/Qwen3.5-9B"
    dtype: str = "bfloat16"
    device: str = "auto"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    )
    max_seq_len: int = 1536
    gradient_checkpointing: bool = False
    teacher_strategy: str = "atomic_clause"  # "atomic_clause" (fast neural Yes/No), "cot", or "direct"
    teacher_use_cot: bool = False            # Legacy flag; superseded when teacher_strategy == "atomic_clause"
    teacher_cot_max_tokens: int = 96
    teacher_clause_threshold: float = 0.55   # P(Yes) threshold for atomic neural entailment
    teacher_prior_floor: float = -4.50       # Null-evidence log-odds floor for contextual prior calibration
    use_llm_paraphrase: bool = False         # False -> zero-hallucination slot-preserving template de-correlation
    seed: int = 42
    # Tiny PyTorch engine specific hyperparameters (CPU testing)
    tiny_hidden_dim: int = 128
    tiny_vocab_size: int = 2048
    tiny_teacher_noise: float = 0.0  # Optional noise injection to test teacher robustness


class BaseLoRAEngine(ABC):
    """Unified engine supporting Cortex-style disable_adapter() teacher mode and LoRA optimization."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.accounting = ComputeAccounting()

    def reset_accounting(self) -> None:
        self.accounting = ComputeAccounting()

    def snapshot_accounting(self) -> ComputeAccounting:
        snap = ComputeAccounting()
        snap.add(self.accounting)
        return snap

    @abstractmethod
    @contextmanager
    def teacher_mode(self) -> Iterator[None]:
        """Temporarily disable shared LoRA adapter to expose uncontaminated frozen base model theta_0."""

    @abstractmethod
    def lora_parameters(self) -> list[torch.nn.Parameter]:
        """Return trainable shared LoRA adapter parameters only (base model stays frozen)."""

    @abstractmethod
    def clone_adapter_state(self) -> dict[str, torch.Tensor]:
        """Deep-copy current shared LoRA adapter weights to CPU."""

    @abstractmethod
    def load_adapter_state(self, state: dict[str, torch.Tensor]) -> None:
        """Restore shared LoRA adapter weights."""

    @abstractmethod
    def reset_adapter(self, seed: int | None = None) -> None:
        """Re-initialize shared LoRA adapter cleanly from frozen base model theta_0."""

    @abstractmethod
    def save_adapter(self, output_dir: str | Path) -> None:
        """Persist shared LoRA adapter checkpoint."""

    @abstractmethod
    def load_adapter(self, input_dir: str | Path) -> None:
        """Load shared LoRA adapter checkpoint from disk."""

    @abstractmethod
    def predict_action_dist(
        self,
        prompt: str,
        action_space: list[str],
        *,
        context_evidence: list[SourceExperience] | None = None,
        use_adapter: bool = True,
        temperature: float = 1.0,
    ) -> dict[str, float]:
        """Compute normalized probability distribution over discrete action_space (no grad)."""

    def predict_action_dist_batch(
        self,
        items: list[tuple[str, list[str]]],
        *,
        use_adapter: bool = True,
        temperature: float = 1.0,
        max_batch_seqs: int = 32,
    ) -> list[dict[str, float]]:
        """Batched no-grad action distributions over multiple (prompt, action_space) queries."""
        return [
            self.predict_action_dist(p, sp, context_evidence=None, use_adapter=use_adapter, temperature=temperature)
            for p, sp in items
        ]

    @abstractmethod
    def action_log_probs_tensor(
        self,
        prompt: str,
        action_space: list[str],
        *,
        use_adapter: bool = True,
    ) -> torch.Tensor:
        """Differentiable log-probability tensor of shape [len(action_space)] for KL/CE optimization."""

    def action_log_probs_batch_tensor(
        self,
        items: list[tuple[str, list[str]]],
        *,
        use_adapter: bool = True,
        max_batch_seqs: int = 10,
    ) -> list[torch.Tensor]:
        """Batched differentiable log-probability tensors for a list of (prompt, action_space) items."""
        return [self.action_log_probs_tensor(p, sp, use_adapter=use_adapter) for p, sp in items]

    def iter_log_probs_chunks(
        self,
        items: list[tuple[str, list[str]]],
        *,
        use_adapter: bool = True,
        max_batch_seqs: int = 10,
        max_grad_tokens: int = 2800,
    ) -> Iterator[tuple[list[int], list[torch.Tensor]]]:
        """Yield (item_indices, log_prob_tensors) one VRAM-bounded chunk at a time so autograd graphs never stack."""
        for idx, (p, sp) in enumerate(items):
            yield [idx], [self.action_log_probs_tensor(p, sp, use_adapter=use_adapter)]

    @abstractmethod
    def sequence_nll_tensor(
        self,
        prompt: str,
        target_action: str,
        *,
        action_space: list[str] | None = None,
        use_adapter: bool = True,
    ) -> torch.Tensor:
        """Differentiable negative log-likelihood scalar (used by SFT, NPO, ATWU, GraphSU)."""

    def sequence_nll_batch_tensor(
        self,
        items: list[tuple[str, str, list[str] | None]],
        *,
        use_adapter: bool = True,
        max_batch_seqs: int = 24,
    ) -> list[torch.Tensor]:
        """Batched differentiable NLL scalars for a list of (prompt, target_action, action_space) items."""
        norm_items: list[tuple[str, list[str]]] = []
        target_indices: list[int] = []
        for prompt, target_action, action_space in items:
            space = list(action_space) if action_space else [target_action]
            if target_action not in space:
                space.append(target_action)
            norm_items.append((prompt, space))
            target_indices.append(space.index(target_action))
        lps = self.action_log_probs_batch_tensor(norm_items, use_adapter=use_adapter, max_batch_seqs=max_batch_seqs)
        return [-lp[idx] for lp, idx in zip(lps, target_indices)]

    @abstractmethod
    def hidden_representation(self, prompt: str, *, use_adapter: bool = False) -> torch.Tensor:
        """L2-normalized hidden state vector for sibling matching, graph edges, and ATWU scorer."""

    def hidden_representation_batch(
        self,
        prompts: list[str],
        *,
        use_adapter: bool = False,
        batch_size: int = 32,
    ) -> list[torch.Tensor]:
        """Batched L2-normalized hidden state vectors."""
        return [self.hidden_representation(p, use_adapter=use_adapter) for p in prompts]

    @abstractmethod
    def hidden_representation_tensor(
        self,
        prompt: str,
        *,
        layer_fraction: float = 0.30,
        use_adapter: bool = True,
        target_action: str | None = None,
    ) -> torch.Tensor:
        """Differentiable intermediate hidden-state tensor on device (used by RMU, ICML 2024)."""

    def rmu_layer_parameters(self, layer_fraction: float = 0.30, num_layers: int = 3) -> list[torch.nn.Parameter]:
        """Return trainable LoRA parameters restricted to the RMU target layers (falls back to all LoRA params)."""
        return self.lora_parameters()

    def generate_text_batch(
        self,
        system_prompt: str,
        user_prompts: list[str],
        *,
        max_new_tokens: int = 80,
        batch_size: int = 8,
    ) -> list[str]:
        """Greedy batched text generation using frozen base model (used by PlugMem Structuring & Reasoning)."""
        return [p[:240] for p in user_prompts]

    @abstractmethod
    def paraphrase_prompt(self, prompt: str, entity: str, *, seed: int = 0) -> str:
        """Generate a surface-decorrelated paraphrase preserving all logical condition slots."""

    @abstractmethod
    def generate_flipped_sibling_prompt(
        self,
        neg_prompt: str,
        premise_slots: dict[str, str],
        retained_evidence: list[SourceExperience],
        *,
        seed: int = 0,
    ) -> tuple[str, dict[str, str]] | None:
        """Tier-2 counterfactual condition flip using frozen base model conditioned on S_-A."""

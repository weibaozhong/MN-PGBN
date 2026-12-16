"""Abstract model engine interface decoupling online LoRA serving, frozen base teacher, and LoRA optimization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import torch

from mn_pgbn.schemas import ComputeAccounting, SourceExperience


@dataclass
class ModelConfig:
    """Configuration for HuggingFace+PEFT LoRA engine (GPU) or Tiny PyTorch LoRA engine (CPU)."""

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
    teacher_strategy: str = "atomic_clause"  # "atomic_clause", "cot", or "direct"
    teacher_use_cot: bool = False
    teacher_cot_max_tokens: int = 96
    teacher_clause_threshold: float = 0.55
    use_llm_paraphrase: bool = False
    seed: int = 42
    # CPU Tiny PyTorch engine hyperparameters
    tiny_hidden_dim: int = 128
    tiny_vocab_size: int = 2048
    tiny_teacher_noise: float = 0.0


class BaseLoRAEngine(ABC):
    """Unified engine interface for online shared-LoRA inference and offline counterfactual withdrawal."""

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

    @abstractmethod
    def action_log_probs_tensor(
        self,
        prompt: str,
        action_space: list[str],
        *,
        use_adapter: bool = True,
    ) -> torch.Tensor:
        """Differentiable log-probability tensor of shape [len(action_space)] for KL and Logit-Margin optimization."""

    @abstractmethod
    def hidden_representation(self, prompt: str, *, use_adapter: bool = False) -> torch.Tensor:
        """L2-normalized hidden state vector for Phase 3 Tier-3 nearest-sibling matching."""

    @abstractmethod
    def paraphrase_prompt(self, prompt: str, entity: str, *, seed: int = 0) -> str:
        """Generate a surface-decorrelated prompt view preserving logical condition slots."""

    @abstractmethod
    def generate_flipped_sibling_prompt(
        self,
        neg_prompt: str,
        premise_slots: dict[str, str],
        retained_evidence: list[SourceExperience],
        *,
        seed: int = 0,
    ) -> tuple[str, dict[str, str]] | None:
        """Phase 3 Tier-2 minimal condition flip conditioned on retained evidence S_-A."""

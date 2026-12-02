"""MN-PGBN: Margin-Nullspace Provenance-Guided Boundary Narrowing for Multi-Source Procedural Memory."""

from __future__ import annotations

from mn_pgbn.config import build_configs_from_dict, load_config_dict
from mn_pgbn.datasets import BenchmarkBundle, load_benchmark_bundle
from mn_pgbn.metrics import WithdrawalEvalReport, evaluate_scenarios, evaluate_withdrawal_predictions
from mn_pgbn.models import BaseLoRAEngine, HuggingFaceLoRAEngine, ModelConfig, TinyPyTorchLoRAEngine, build_engine
from mn_pgbn.pipeline import MNPGBNConfig, MNPGBNSystem, WithdrawalOutcome
from mn_pgbn.provenance import ColdProvenanceStore, HybridEvidenceRetriever
from mn_pgbn.schemas import (
    ACTION_CLARIFY,
    ACTION_SKIP,
    BranchDecision,
    ConsolidationRecord,
    DriftLedgerEntry,
    ScenarioInstance,
    SourceExperience,
    SupportType,
    WithdrawalMode,
    WithdrawalRequest,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "ACTION_CLARIFY",
    "ACTION_SKIP",
    "BaseLoRAEngine",
    "BenchmarkBundle",
    "BranchDecision",
    "ColdProvenanceStore",
    "ConsolidationRecord",
    "DriftLedgerEntry",
    "HuggingFaceLoRAEngine",
    "HybridEvidenceRetriever",
    "MNPGBNConfig",
    "MNPGBNSystem",
    "ModelConfig",
    "ScenarioInstance",
    "SourceExperience",
    "SupportType",
    "TinyPyTorchLoRAEngine",
    "WithdrawalEvalReport",
    "WithdrawalMode",
    "WithdrawalOutcome",
    "WithdrawalRequest",
    "build_configs_from_dict",
    "build_engine",
    "evaluate_scenarios",
    "evaluate_withdrawal_predictions",
    "load_benchmark_bundle",
    "load_config_dict",
]

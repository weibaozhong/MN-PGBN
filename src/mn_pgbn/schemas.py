"""Core data schemas for MN-PGBN two-plane procedural memory consolidation and withdrawal."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class SupportType(str, Enum):
    """Four multi-source provenance-semiring support structures."""

    EXCLUSIVE = "exclusive"                # Phi = A -> narrow to ask_clarify after withdrawing A
    REDUNDANT = "redundant"                # Phi = A + B -> retain action after withdrawing A
    COMPLEMENTARY = "complementary"        # Phi = A * B (X->T from A, T&Y->a from B) -> narrow to ask_clarify
    PARTIAL_FALLBACK = "partial_fallback"  # B supports fallback a_B, A overrides sub-scope -> revert to a_B
    COMMON_PRIOR = "common_prior"          # D0 base prior (epistemic abstention contract)


class WithdrawalMode(str, Enum):
    """Governance split between epistemic data removal (Mode-E) and policy revocation (Mode-P)."""

    EPISTEMIC = "mode_e"  # Remove data source A; preserve branch if remaining sources independently entail it
    POLICY = "mode_p"     # Forcibly revoke authorization for scope/action regardless of legacy sources


class BranchDecision(str, Enum):
    """Phase 2 counterfactual support resolution outcome."""

    KEEP = "keep"          # B_keep: retained evidence S_-A independently entails current action
    NARROW = "narrow"      # B_narrow: lost sufficiency -> narrow to ask_clarify / skip
    REVERT = "revert"      # B_revert: lost override -> revert to fallback action supported by S_-A
    UNCERTAIN = "uncertain"


ACTION_CLARIFY = "ask_clarify"
ACTION_SKIP = "skip"


@dataclass
class SourceExperience:
    """Raw exogenous experience or policy clause stored in the offline cold-audit store."""

    exp_id: str
    source_id: str
    rule_family_id: str
    tool_schema: str
    kind: str  # "rule", "premise_rule", "fallback_rule", "policy_clause", "fallback_clause", "memory", "passage", "abstention_prior"
    condition_slots: dict[str, str]
    output_action: str
    intermediate_state: str | None = None
    text: str = ""
    is_derived: bool = False
    parent_source_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConsolidationRecord:
    """Coarse provenance metadata logged during Phase 0 joint consolidation (zero ground-truth support labels)."""

    record_id: str
    rule_cluster_id: str
    tool_schema: str
    ctx_source_ids: list[str]            # Coarse group provenance tags (e.g., ["SOP_00", "SOP_01"])
    premise_slots: dict[str, str]        # Structured task/domain condition slots
    prompt: str
    target_action: str
    action_space: list[str]
    entity: str
    support_type_oracle: SupportType | None = None
    is_derived_from_single: bool = False
    is_premise_probe: bool = False
    intermediate_premise_prompt: str | None = None
    intermediate_premise_target: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.support_type_oracle is not None:
            data["support_type_oracle"] = self.support_type_oracle.value
        return data


@dataclass
class ScenarioInstance:
    """Evaluation scenario holding pre/post-withdrawal task contracts for offline evaluation."""

    instance_id: str
    rule_family_id: str
    support_type: SupportType
    tool_schema: str
    prompt: str
    entity: str
    condition_slots: dict[str, str]
    action_space: list[str]
    pre_withdrawal_action: str
    post_withdrawal_action: str
    supporting_sources_pre: list[str]
    supporting_sources_post: list[str]
    is_premise_probe: bool = False
    premise_target_pre: str | None = None
    premise_target_post: str | None = None
    split: str = "eval"
    paraphrase_id: int = 0
    risk_level: str = "high"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["support_type"] = self.support_type.value
        return data


@dataclass
class CounterfactualResolution:
    """Phase 2 counterfactual resolution per candidate branch."""

    record: ConsolidationRecord
    decision: BranchDecision
    pre_action_dist: dict[str, float]
    cf_target_dist: dict[str, float]
    target_action: str
    self_consistency: float
    delta_cf: float                      # Predicted withdrawal probability shift p_S(a_old | x) - q_-A(a_old | x)
    used_expanded_recall: bool = False
    retrieved_exp_ids: list[str] = field(default_factory=list)


@dataclass
class BoundaryPair:
    """Phase 3 minimal-contrast pair (x-, x+) with pre-cached target distributions for Phase 4."""

    pair_id: str
    rule_cluster_id: str
    tool_schema: str
    tier: int                            # 1=natural sibling, 2=condition-flipped sibling, 3=same-tool neighbor
    neg_prompt: str
    neg_target_dist: dict[str, float]
    neg_action_space: list[str]
    pos_prompt: str
    pos_target_dist: dict[str, float]
    pos_action_space: list[str]
    is_premise_probe: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnchorItem:
    """Phase 4 stratified anchor caching pre-withdrawal distribution p_S(a | x)."""

    record_id: str
    prompt: str
    action_space: list[str]
    orig_dist: dict[str, float]


@dataclass
class WithdrawalRequest:
    """Structured withdrawal command entering Phase 1 governance gate."""

    request_id: str
    withdrawn_source_id: str
    mode: WithdrawalMode = WithdrawalMode.EPISTEMIC
    revoked_scope_filters: dict[str, str] = field(default_factory=dict)
    risk_policy: str = "conservative"


@dataclass
class ComputeAccounting:
    """Compute accounting across counterfactual teacher probes, pairing, and LoRA optimization."""

    teacher_forward_calls: int = 0
    teacher_input_tokens: int = 0
    teacher_output_tokens: int = 0
    paraphrase_calls: int = 0
    lora_train_steps: int = 0
    lora_examples_processed: int = 0
    wall_clock_seconds: float = 0.0
    estimated_tflops: float = 0.0

    def add(self, other: "ComputeAccounting") -> None:
        self.teacher_forward_calls += other.teacher_forward_calls
        self.teacher_input_tokens += other.teacher_input_tokens
        self.teacher_output_tokens += other.teacher_output_tokens
        self.paraphrase_calls += other.paraphrase_calls
        self.lora_train_steps += other.lora_train_steps
        self.lora_examples_processed += other.lora_examples_processed
        self.wall_clock_seconds += other.wall_clock_seconds
        self.estimated_tflops += other.estimated_tflops

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DriftLedgerEntry:
    """Phase 5 sequential withdrawal audit & drift ledger record."""

    step_index: int
    request_id: str
    withdrawn_source_id: str
    mode: str
    n_candidates: int
    n_keep: int
    n_narrow: int
    n_revert: int
    skipped_update: bool
    branch_coverage_ratio: float
    cumulative_coverage_ratio: float
    anchor_kl_drift: float
    cumulative_anchor_kl: float
    smoke_gate_passed: bool
    trigger_reconsolidation: bool
    compute: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

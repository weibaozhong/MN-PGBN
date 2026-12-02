"""Unit tests for Phase 2 Equivalence-Class Consensus, Early-Exit, and Phase 3 Sibling Pairing."""

from __future__ import annotations

from mn_pgbn.models import ModelConfig, build_engine
from mn_pgbn.pipeline import (
    Phase2Config,
    Phase3Config,
    run_phase1_governance,
    run_phase2_counterfactual,
    run_phase3_pairing,
)
from mn_pgbn.provenance import ColdProvenanceStore
from mn_pgbn.schemas import (
    ACTION_CLARIFY,
    BranchDecision,
    ConsolidationRecord,
    SourceExperience,
    WithdrawalMode,
    WithdrawalRequest,
)


def test_phase2_three_rep_consensus_filters_outlier_ticket():
    engine = build_engine(ModelConfig(backend="tiny_pytorch", device="cpu", seed=42))
    raw_exp = {
        "D0": [
            SourceExperience(
                exp_id="D0_0",
                source_id="D0",
                rule_family_id="GLOBAL_PRIOR",
                tool_schema="all",
                kind="abstention_prior",
                condition_slots={},
                output_action=ACTION_CLARIFY,
                text="Abstain with ask_clarify when policy authorization is absent.",
            )
        ],
        "POL_00": [
            SourceExperience(
                exp_id="P0",
                source_id="POL_00",
                rule_family_id="FAM_CANCEL",
                tool_schema="retail",
                kind="policy_clause",
                condition_slots={"intent": "cancel"},
                output_action="cancel_pending_order",
                text="Cancel pending order policy.",
            )
        ],
        "POL_01": [
            SourceExperience(
                exp_id="P1",
                source_id="POL_01",
                rule_family_id="FAM_CANCEL",
                tool_schema="retail",
                kind="fallback_clause",
                condition_slots={"intent": "cancel"},
                output_action="transfer_to_human_agents",
                text="Escalate cancel requests to human agents when automated policy is unavailable.",
            ),
            SourceExperience(
                exp_id="P2",
                source_id="POL_01",
                rule_family_id="FAM_EXCHANGE",
                tool_schema="retail",
                kind="policy_clause",
                condition_slots={"intent": "exchange"},
                output_action="exchange_delivered_order_items",
                text="Exchange delivered order items policy.",
            ),
        ],
    }

    action_space = ["cancel_pending_order", "exchange_delivered_order_items", "transfer_to_human_agents", ACTION_CLARIFY]
    recs = [
        ConsolidationRecord(
            record_id=f"R_{i}",
            rule_cluster_id="FAM_CANCEL",
            tool_schema="retail",
            ctx_source_ids=["POL_00", "POL_01"],
            premise_slots={"domain": "retail", "policy_action": "cancel_pending_order"},
            prompt=(
                f"Customer ticket T_{i}: Please cancel my pending order #{100+i}."
                if i < 3
                else "Customer ticket T_3: Long noisy multi-intent message mentioning exchange_delivered_order_items and cancel pending order #103 with extra chatter " * 3
            ),
            target_action="cancel_pending_order",
            action_space=action_space,
            entity=f"T_{i}",
        )
        for i in range(4)
    ]

    store = ColdProvenanceStore(raw_exp, recs)
    p1 = run_phase1_governance(
        store, WithdrawalRequest(request_id="REQ_C", withdrawn_source_id="POL_00", mode=WithdrawalMode.EPISTEMIC)
    )
    p2 = run_phase2_counterfactual(engine, p1, Phase2Config(equiv_consensus_k=3, use_equiv_class_dedup=True))
    assert len(p2.revert_resolutions) == 4
    assert all(r.decision == BranchDecision.REVERT for r in p2.all_resolutions)
    assert all(r.target_action == "transfer_to_human_agents" for r in p2.all_resolutions)

    # Phase 3 must NOT trigger Tier-2 structured slot flips on natural-language policy clauses
    pairs = run_phase3_pairing(engine, p1, p2, Phase3Config(decorr_views=1))
    assert all(p.tier != 2 for p in pairs)

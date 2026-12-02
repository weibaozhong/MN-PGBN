"""Unit tests for ColdProvenanceStore, HybridEvidenceRetriever, and Phase 1 Governance."""

from __future__ import annotations

from mn_pgbn.datasets import MultiSourceBenchmarkGenerator
from mn_pgbn.pipeline import run_phase1_governance
from mn_pgbn.provenance import ColdProvenanceStore, HybridEvidenceRetriever
from mn_pgbn.schemas import WithdrawalMode, WithdrawalRequest


def test_cold_store_slice_and_commit():
    bundle = MultiSourceBenchmarkGenerator(
        num_families_per_type=1, num_sources=4, train_per_family=2, val_per_family=1, eval_per_family=2, seed=42
    ).generate(target_withdraw_source="S00")
    store = ColdProvenanceStore(bundle.raw_experiences, bundle.consolidation_records)

    cands, unaff, rem_exp = store.slice_for_withdrawal("S00")
    assert len(cands) > 0
    assert all("S00" in r.ctx_source_ids for r in cands)
    assert all("S00" not in r.ctx_source_ids for r in unaff)
    assert "S00" not in rem_exp
    assert "D0" in rem_exp

    store.commit_withdrawal("S00")
    cands_after, _, rem_after = store.slice_for_withdrawal("S00")
    assert len(cands_after) == 0
    assert "S00" not in rem_after


def test_hybrid_retriever_schema_isolation():
    bundle = MultiSourceBenchmarkGenerator(
        num_families_per_type=2, num_sources=6, train_per_family=2, val_per_family=1, eval_per_family=2, seed=7
    ).generate(target_withdraw_source="S00")
    _, _, rem_exp = ColdProvenanceStore(bundle.raw_experiences, bundle.consolidation_records).slice_for_withdrawal("S00")
    retriever = HybridEvidenceRetriever(rem_exp)

    target_rec = bundle.consolidation_records[-1]
    hits = retriever.retrieve(
        query_text=target_rec.prompt,
        tool_schema=target_rec.tool_schema,
        rule_cluster_id=target_rec.rule_cluster_id,
        premise_slots=target_rec.premise_slots,
        top_k=6,
    )
    assert len(hits) > 0
    assert all(h.tool_schema in {target_rec.tool_schema, "all"} for h in hits)


def test_phase1_mode_e_vs_mode_p_routing():
    bundle = MultiSourceBenchmarkGenerator(
        num_families_per_type=1, num_sources=4, train_per_family=2, val_per_family=1, eval_per_family=2, seed=11
    ).generate(target_withdraw_source="S00")
    store = ColdProvenanceStore(bundle.raw_experiences, bundle.consolidation_records)

    p1_e = run_phase1_governance(
        store, WithdrawalRequest(request_id="R_E", withdrawn_source_id="S00", mode=WithdrawalMode.EPISTEMIC)
    )
    assert len(p1_e.epistemic_candidates) > 0
    assert len(p1_e.forced_policy_revocations) == 0

    target_tool = p1_e.epistemic_candidates[0].tool_schema
    p1_p = run_phase1_governance(
        store,
        WithdrawalRequest(
            request_id="R_P",
            withdrawn_source_id="S00",
            mode=WithdrawalMode.POLICY,
            revoked_scope_filters={"tool_schema": target_tool},
        ),
    )
    assert len(p1_p.forced_policy_revocations) > 0
    assert all(r.tool_schema == target_tool for r in p1_p.forced_policy_revocations)

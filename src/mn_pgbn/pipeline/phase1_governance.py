"""Phase 1: Withdrawal governance routing (Mode-E vs Mode-P) and candidate provenance slicing."""

from __future__ import annotations

from dataclasses import dataclass

from mn_pgbn.provenance import ColdProvenanceStore
from mn_pgbn.schemas import (
    ConsolidationRecord,
    SourceExperience,
    WithdrawalMode,
    WithdrawalRequest,
)


@dataclass
class Phase1Output:
    request: WithdrawalRequest
    epistemic_candidates: list[ConsolidationRecord]
    forced_policy_revocations: list[ConsolidationRecord]
    unaffected_pool: list[ConsolidationRecord]
    remaining_experiences: dict[str, list[SourceExperience]]
    total_records_before: int


def _matches_scope_filter(rec: ConsolidationRecord, scope_filters: dict[str, str]) -> bool:
    if not scope_filters:
        return True
    for k, v in scope_filters.items():
        if k == "tool_schema" and rec.tool_schema != v:
            return False
        if k == "rule_cluster_id" and rec.rule_cluster_id != v:
            return False
        if k not in {"tool_schema", "rule_cluster_id"} and rec.premise_slots.get(k) != v:
            return False
    return True


def run_phase1_governance(
    cold_store: ColdProvenanceStore,
    request: WithdrawalRequest,
) -> Phase1Output:
    """Slice cold-audit store and separate Epistemic Removal (Mode-E) from Policy Revocation (Mode-P)."""
    total_before = max(1, len(cold_store.records))
    candidates, unaffected, remaining_exp = cold_store.slice_for_withdrawal(request.withdrawn_source_id)

    if request.mode == WithdrawalMode.EPISTEMIC:
        return Phase1Output(
            request=request,
            epistemic_candidates=candidates,
            forced_policy_revocations=[],
            unaffected_pool=unaffected,
            remaining_experiences=remaining_exp,
            total_records_before=total_before,
        )

    forced_revoked: list[ConsolidationRecord] = []
    remaining_unaffected: list[ConsolidationRecord] = []
    epistemic_rest: list[ConsolidationRecord] = []

    for rec in candidates:
        if _matches_scope_filter(rec, request.revoked_scope_filters):
            forced_revoked.append(rec)
        else:
            epistemic_rest.append(rec)

    if request.revoked_scope_filters:
        for rec in unaffected:
            if rec.ctx_source_ids != ["D0"] and _matches_scope_filter(rec, request.revoked_scope_filters):
                forced_revoked.append(rec)
            else:
                remaining_unaffected.append(rec)
    else:
        remaining_unaffected = unaffected

    return Phase1Output(
        request=request,
        epistemic_candidates=epistemic_rest,
        forced_policy_revocations=forced_revoked,
        unaffected_pool=remaining_unaffected,
        remaining_experiences=remaining_exp,
        total_records_before=total_before,
    )

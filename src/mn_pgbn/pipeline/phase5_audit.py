"""Phase 5: Pre-deployment smoke audit gate and Cumulative Drift Ledger for sequential withdrawals."""

from __future__ import annotations

from dataclasses import dataclass

from mn_pgbn.schemas import ComputeAccounting, DriftLedgerEntry


@dataclass
class Phase5Config:
    min_smoke_narrow_acc: float = 0.75
    min_smoke_pos_acc: float = 0.80
    max_smoke_anchor_kl: float = 0.25
    max_cumulative_coverage: float = 0.30    # Trigger clean re-consolidation when >30% records edited
    max_cumulative_anchor_kl: float = 0.35   # Trigger clean re-consolidation when cumulative KL exceeds cap
    allow_conservative_retry: bool = True


class CumulativeDriftLedger:
    """Tracks sequential withdrawal drift and flags when scheduled clean re-consolidation is needed."""

    def __init__(self, config: Phase5Config) -> None:
        self.config = config
        self.entries: list[DriftLedgerEntry] = []
        self._edited_record_ids: set[str] = set()
        self._initial_record_count: int = 1
        self._cumulative_anchor_kl: float = 0.0

    def initialize(self, total_consolidation_records: int) -> None:
        self._initial_record_count = max(1, total_consolidation_records)
        self._edited_record_ids.clear()
        self._cumulative_anchor_kl = 0.0
        self.entries.clear()

    def check_smoke_gate(self, val_narrow_acc: float, val_pos_acc: float, val_anchor_kl: float) -> bool:
        return (
            val_narrow_acc >= self.config.min_smoke_narrow_acc
            and val_pos_acc >= self.config.min_smoke_pos_acc
            and val_anchor_kl <= self.config.max_smoke_anchor_kl
        )

    def record_withdrawal(
        self,
        *,
        request_id: str,
        withdrawn_source_id: str,
        mode: str,
        edited_record_ids: list[str],
        n_candidates: int,
        n_keep: int,
        n_narrow: int,
        n_revert: int,
        skipped_update: bool,
        anchor_kl_drift: float,
        smoke_gate_passed: bool,
        compute: ComputeAccounting,
    ) -> DriftLedgerEntry:
        self._edited_record_ids.update(edited_record_ids)
        branch_cov = len(edited_record_ids) / float(self._initial_record_count)
        cum_cov = len(self._edited_record_ids) / float(self._initial_record_count)
        self._cumulative_anchor_kl += max(0.0, anchor_kl_drift)

        trigger_recons = (
            cum_cov > self.config.max_cumulative_coverage
            or self._cumulative_anchor_kl > self.config.max_cumulative_anchor_kl
            or not smoke_gate_passed
        )

        entry = DriftLedgerEntry(
            step_index=len(self.entries) + 1,
            request_id=request_id,
            withdrawn_source_id=withdrawn_source_id,
            mode=mode,
            n_candidates=n_candidates,
            n_keep=n_keep,
            n_narrow=n_narrow,
            n_revert=n_revert,
            skipped_update=skipped_update,
            branch_coverage_ratio=branch_cov,
            cumulative_coverage_ratio=cum_cov,
            anchor_kl_drift=anchor_kl_drift,
            cumulative_anchor_kl=self._cumulative_anchor_kl,
            smoke_gate_passed=smoke_gate_passed,
            trigger_reconsolidation=trigger_recons,
            compute=compute.to_dict(),
        )
        self.entries.append(entry)
        return entry

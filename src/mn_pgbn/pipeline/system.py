"""MN-PGBN End-to-End Two-Plane System Controller (Online Serving + Offline Cold-Audit Withdrawal)."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable, Sequence

from mn_pgbn.models.base_engine import BaseLoRAEngine
from mn_pgbn.pipeline.phase0_consolidate import (
    Phase0Config,
    rebuild_clean_records_from_store,
    run_phase0_consolidation,
)
from mn_pgbn.pipeline.phase1_governance import Phase1Output, run_phase1_governance
from mn_pgbn.pipeline.phase2_counterfactual import Phase2Config, Phase2Output, run_phase2_counterfactual
from mn_pgbn.pipeline.phase3_pairing import Phase3Config, run_phase3_pairing
from mn_pgbn.pipeline.phase4_distill import Phase4Config, Phase4Result, run_phase4_distillation
from mn_pgbn.pipeline.phase5_audit import CumulativeDriftLedger, Phase5Config
from mn_pgbn.provenance import ColdProvenanceStore
from mn_pgbn.schemas import (
    BoundaryPair,
    ComputeAccounting,
    ConsolidationRecord,
    DriftLedgerEntry,
    SourceExperience,
    WithdrawalRequest,
)


@dataclass
class MNPGBNConfig:
    phase0: Phase0Config = field(default_factory=Phase0Config)
    phase2: Phase2Config = field(default_factory=Phase2Config)
    phase3: Phase3Config = field(default_factory=Phase3Config)
    phase4: Phase4Config = field(default_factory=Phase4Config)
    phase5: Phase5Config = field(default_factory=Phase5Config)


@dataclass
class WithdrawalOutcome:
    phase1: Phase1Output
    phase2: Phase2Output
    pairs: list[BoundaryPair]
    phase4: Phase4Result | None
    ledger_entry: DriftLedgerEntry
    retried_conservatively: bool
    compute: ComputeAccounting
    phase2_compute: ComputeAccounting = field(default_factory=ComputeAccounting)


class MNPGBNSystem:
    """Two-plane parametric procedural memory system with offline provenance-guided withdrawal."""

    def __init__(self, engine: BaseLoRAEngine, config: MNPGBNConfig | None = None) -> None:
        self.engine = engine
        self.config = config or MNPGBNConfig()
        self.cold_store: ColdProvenanceStore | None = None
        self.ledger = CumulativeDriftLedger(self.config.phase5)
        self._initial_adapter_state: dict | None = None
        self._initial_anchor_dists: dict[str, dict[str, float]] = {}
        self._reverted_record_ids: set[str] = set()

    def consolidate(
        self,
        records: Sequence[ConsolidationRecord],
        raw_experiences: dict[str, list[SourceExperience]],
    ) -> ComputeAccounting:
        """Phase 0: Consolidate multi-source experiences into shared LoRA and initialize cold audit store."""
        self.cold_store, acc = run_phase0_consolidation(
            self.engine, records, raw_experiences, self.config.phase0
        )
        self.ledger.initialize(len(records))
        self._initial_adapter_state = self.engine.clone_adapter_state()
        self._initial_anchor_dists.clear()
        self._reverted_record_ids.clear()
        return acc

    def attach_state(self, cold_store: ColdProvenanceStore) -> None:
        """Attach an already-consolidated adapter and cold provenance store."""
        self.cold_store = deepcopy(cold_store)
        self.ledger.initialize(len(cold_store.records))
        self._initial_adapter_state = self.engine.clone_adapter_state()
        self._initial_anchor_dists.clear()
        self._reverted_record_ids.clear()

    def online_infer(self, prompt: str, action_space: list[str]) -> dict[str, float]:
        """Online Inference Plane: ZERO retrieval, ZERO external context, direct shared LoRA scoring."""
        return self.engine.predict_action_dist(
            prompt, action_space, context_evidence=None, use_adapter=True
        )

    def withdraw(
        self,
        request: WithdrawalRequest,
        *,
        oracle_resolver: Callable[[dict[str, str], str, set[str], bool], str] | None = None,
        commit_store: bool = True,
        cached_phase2: Phase2Output | None = None,
        auto_reconsolidate_if_triggered: bool = False,
    ) -> WithdrawalOutcome:
        """Offline Withdrawal Plane: Execute Phases 1 -> 5 for a source withdrawal request."""
        if self.cold_store is None:
            raise RuntimeError("MNPGBNSystem has no consolidated state. Call consolidate() or attach_state() first.")

        self.engine.reset_accounting()
        pre_adapter_snapshot = self.engine.clone_adapter_state()

        # Phase 1: Governance routing & candidate slicing
        p1 = run_phase1_governance(self.cold_store, request)

        # Phase 2: Recall-first S_-A retrieval + equivalence-class counterfactual attribution
        p2 = (
            cached_phase2
            if cached_phase2 is not None
            else run_phase2_counterfactual(
                self.engine, p1, self.config.phase2, oracle_resolver=oracle_resolver
            )
        )
        p2_acc = self.engine.snapshot_accounting()

        # Redundancy short-circuit: zero gradient steps when all branches remain independently supported
        if p2.skipped_update:
            acc = self.engine.snapshot_accounting()
            entry = self.ledger.record_withdrawal(
                request_id=request.request_id,
                withdrawn_source_id=request.withdrawn_source_id,
                mode=request.mode.value,
                edited_record_ids=[],
                n_candidates=len(p2.all_resolutions),
                n_keep=len(p2.keep_resolutions),
                n_narrow=0,
                n_revert=0,
                skipped_update=True,
                anchor_kl_drift=0.0,
                smoke_gate_passed=True,
                compute=acc,
            )
            if commit_store:
                self.cold_store.commit_withdrawal(request.withdrawn_source_id)
            return WithdrawalOutcome(
                phase1=p1,
                phase2=p2,
                pairs=[],
                phase4=None,
                ledger_entry=entry,
                retried_conservatively=False,
                compute=acc,
                phase2_compute=p2_acc,
            )

        seq_step = len(self.ledger.entries) + 1
        if self._initial_adapter_state is None:
            self._initial_adapter_state = deepcopy(pre_adapter_snapshot)

        # Phase 3: Three-tier minimal-contrast sibling pairing with bilateral surface de-correlation
        pairs = run_phase3_pairing(self.engine, p1, p2, self.config.phase3)

        # Phase 4: Dual Logit-Margin Nullspace Projected Narrowing with persistent initial-state anchors
        p4 = run_phase4_distillation(
            self.engine,
            pairs,
            p1.unaffected_pool,
            self.config.phase4,
            keep_resolutions=p2.keep_resolutions,
            reference_anchor_dists=self._initial_anchor_dists,
            initial_adapter_state=self._initial_adapter_state,
            reverted_record_ids=self._reverted_record_ids,
            sequential_step=seq_step,
        )

        # Phase 5: Held-out validation gate + conservative re-optimization + Cumulative Drift Ledger
        passed = self.ledger.check_smoke_gate(p4.val_narrow_acc, p4.val_pos_acc, p4.val_anchor_kl)
        retried = False
        if not passed and self.config.phase5.allow_conservative_retry:
            retried = True
            first_pass_snapshot = self.engine.clone_adapter_state()
            over_deleted_or_drifted = (
                p4.val_pos_acc < self.config.phase5.min_smoke_pos_acc
                or p4.val_anchor_kl > self.config.phase5.max_smoke_anchor_kl
            )
            retry_cfg = deepcopy(self.config.phase4)
            retry_cfg.seed = self.config.phase4.seed + 1009
            if over_deleted_or_drifted:
                self.engine.load_adapter_state(pre_adapter_snapshot)
                retry_cfg.lr *= 0.65
                retry_cfg.lambda_adj *= 1.4
                retry_cfg.lambda_bg *= 1.4
                retry_cfg.max_steps = max(4, int(round(retry_cfg.max_steps * 0.6)))
            else:
                retry_cfg.lr *= 0.85
                retry_cfg.max_steps = max(4, int(round(retry_cfg.max_steps * 0.4)))
            retry_cfg.eval_every = max(1, retry_cfg.max_steps)

            p4_retry = run_phase4_distillation(
                self.engine,
                pairs,
                p1.unaffected_pool,
                retry_cfg,
                keep_resolutions=p2.keep_resolutions,
                reference_anchor_dists=self._initial_anchor_dists,
                initial_adapter_state=self._initial_adapter_state,
                reverted_record_ids=self._reverted_record_ids,
                sequential_step=seq_step,
            )
            passed_retry = self.ledger.check_smoke_gate(
                p4_retry.val_narrow_acc, p4_retry.val_pos_acc, p4_retry.val_anchor_kl
            )
            if passed_retry or (
                p4_retry.val_narrow_acc + p4_retry.val_pos_acc - p4_retry.val_anchor_kl
                >= p4.val_narrow_acc + p4.val_pos_acc - p4.val_anchor_kl
            ):
                p4 = p4_retry
                passed = passed_retry
            else:
                self.engine.load_adapter_state(first_pass_snapshot)

        edited_ids = [r.record.record_id for r in (p2.narrow_resolutions + p2.revert_resolutions)]
        acc = self.engine.snapshot_accounting()
        entry = self.ledger.record_withdrawal(
            request_id=request.request_id,
            withdrawn_source_id=request.withdrawn_source_id,
            mode=request.mode.value,
            edited_record_ids=edited_ids,
            n_candidates=len(p2.all_resolutions),
            n_keep=len(p2.keep_resolutions),
            n_narrow=len(p2.narrow_resolutions),
            n_revert=len(p2.revert_resolutions),
            skipped_update=False,
            anchor_kl_drift=p4.val_anchor_kl,
            smoke_gate_passed=passed,
            compute=acc,
        )

        if commit_store:
            rev_map = {r.record.record_id: r.target_action for r in p2.revert_resolutions}
            self._reverted_record_ids.update(rev_map.keys())
            self.cold_store.commit_withdrawal(
                request.withdrawn_source_id,
                narrowed_record_ids={r.record.record_id for r in p2.narrow_resolutions},
                reverted_actions=rev_map,
            )
            if auto_reconsolidate_if_triggered and entry.trigger_reconsolidation:
                self.reconsolidate_clean()

        return WithdrawalOutcome(
            phase1=p1,
            phase2=p2,
            pairs=pairs,
            phase4=p4,
            ledger_entry=entry,
            retried_conservatively=retried,
            compute=acc,
            phase2_compute=p2_acc,
        )

    def reconsolidate_clean(self) -> ComputeAccounting:
        """Scheduled clean re-consolidation from remaining cold-store evidence when cumulative drift exceeds cap."""
        if self.cold_store is None:
            raise RuntimeError("No cold store attached.")
        rebuilt_recs = rebuild_clean_records_from_store(
            self.engine, self.cold_store, top_k=self.config.phase2.top_k_initial
        )
        return self.consolidate(rebuilt_recs, self.cold_store.raw_experiences)

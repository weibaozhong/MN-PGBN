"""Programmatic API Walkthrough: Two-Plane MN-PGBN Sequential Source Withdrawal & Governance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mn_pgbn import (
    MNPGBNConfig,
    MNPGBNSystem,
    ModelConfig,
    WithdrawalMode,
    WithdrawalRequest,
    build_engine,
)
from mn_pgbn.datasets import MultiSourceBenchmarkGenerator
from mn_pgbn.pipeline import Phase0Config, Phase2Config, Phase3Config, Phase4Config


def main() -> None:
    # 1. Generate a compact multi-source procedural rule bundle (exclusive, redundant, complementary, fallback)
    bundle = MultiSourceBenchmarkGenerator(
        num_families_per_type=2,
        num_sources=6,
        train_per_family=4,
        val_per_family=2,
        eval_per_family=4,
        d0_prior_examples=20,
        seed=42,
    ).generate(target_withdraw_source="S00")

    engine = build_engine(ModelConfig(backend="tiny_pytorch", device="cpu", seed=42))
    cfg = MNPGBNConfig(
        phase0=Phase0Config(epochs=10, batch_size=8, lr=3e-3, include_premise_supervision=True),
        phase2=Phase2Config(tau_sup=0.72, tau_low=0.25, include_premise_probes=True),
        phase3=Phase3Config(tau_sup=0.72, decorr_views=2),
        phase4=Phase4Config(lr=2e-3, batch_size=6, max_steps=30, eval_every=10),
    )
    system = MNPGBNSystem(engine, cfg)

    # 2. Phase 0: Joint consolidation into shared LoRA
    system.consolidate(bundle.consolidation_records, bundle.raw_experiences)
    sample = bundle.eval_scenarios[0]
    print("[Online Plane - Pre-Withdrawal]", sample.instance_id, "->", system.online_infer(sample.prompt, sample.action_space))

    # 3. Step 1 Withdrawal (Mode-E Epistemic): Withdraw source S00
    out_e = system.withdraw(
        WithdrawalRequest(request_id="REQ_STEP_1", withdrawn_source_id="S00", mode=WithdrawalMode.EPISTEMIC)
    )
    print(
        f"[Step 1 Mode-E -S00] keep={out_e.ledger_entry.n_keep}, narrow={out_e.ledger_entry.n_narrow}, "
        f"revert={out_e.ledger_entry.n_revert}, steps={out_e.compute.lora_train_steps}, "
        f"smoke_gate={out_e.ledger_entry.smoke_gate_passed}"
    )

    # 4. Step 2 Withdrawal (Mode-P Policy Revocation): Forcibly revoke authorization on tool 'audit_gate'
    out_p = system.withdraw(
        WithdrawalRequest(
            request_id="REQ_STEP_2",
            withdrawn_source_id="S01",
            mode=WithdrawalMode.POLICY,
            revoked_scope_filters={"tool_schema": "audit_gate"},
        )
    )
    print(
        f"[Step 2 Mode-P -S01 (audit_gate)] narrow={out_p.ledger_entry.n_narrow}, "
        f"cum_coverage={out_p.ledger_entry.cumulative_coverage_ratio:.2%}, "
        f"trigger_reconsolidation={out_p.ledger_entry.trigger_reconsolidation}"
    )

    print("\n=== Full Sequential Drift Ledger ===")
    print(json.dumps([e.to_dict() for e in system.ledger.entries], indent=2))


if __name__ == "__main__":
    main()

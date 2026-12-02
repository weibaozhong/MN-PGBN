"""End-to-end tests for Logit-Margin Nullspace Projection and Two-Plane MNPGBNSystem."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mn_pgbn import (
    MNPGBNConfig,
    MNPGBNSystem,
    ModelConfig,
    WithdrawalMode,
    WithdrawalRequest,
    build_engine,
    evaluate_scenarios,
    evaluate_withdrawal_predictions,
)
from mn_pgbn.datasets import MultiSourceBenchmarkGenerator
from mn_pgbn.pipeline import Phase0Config, Phase2Config, Phase3Config, Phase4Config
from mn_pgbn.pipeline.phase4_distill import _logit_margin_from_log_probs


def test_logit_margin_saturation_immunity():
    """Verify O(1) gradient norm wrt raw logits even when p(target) -> 0.999999."""
    raw_logits = torch.tensor([16.0, 0.0, -1.0], requires_grad=True)
    log_probs = F.log_softmax(raw_logits, dim=-1)
    margin = _logit_margin_from_log_probs(log_probs, target_idx=0)
    margin.backward()
    assert raw_logits.grad is not None
    assert abs(float(raw_logits.grad[0].item()) - 1.0) < 1e-5


def test_end_to_end_mn_pgbn_withdrawal_and_short_circuit():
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
        phase0=Phase0Config(epochs=12, batch_size=8, lr=3e-3, include_premise_supervision=True),
        phase2=Phase2Config(tau_sup=0.72, tau_low=0.25, include_premise_probes=True),
        phase3=Phase3Config(tau_sup=0.72, decorr_views=2),
        phase4=Phase4Config(lr=2e-3, batch_size=6, max_steps=40, eval_every=10),
    )
    system = MNPGBNSystem(engine, cfg)
    system.consolidate(bundle.consolidation_records, bundle.raw_experiences)

    pre_preds = evaluate_scenarios(lambda s: system.online_infer(s.prompt, s.action_space), bundle.eval_scenarios)
    pre_rep = evaluate_withdrawal_predictions(
        "pre", bundle.eval_scenarios, pre_preds, withdrawn_source_id="S00"
    )

    out = system.withdraw(
        WithdrawalRequest(request_id="REQ_1", withdrawn_source_id="S00", mode=WithdrawalMode.EPISTEMIC)
    )
    post_preds = evaluate_scenarios(lambda s: system.online_infer(s.prompt, s.action_space), bundle.eval_scenarios)
    post_rep = evaluate_withdrawal_predictions(
        "post", bundle.eval_scenarios, post_preds, withdrawn_source_id="S00"
    )

    assert out.ledger_entry.n_keep > 0
    assert out.ledger_entry.n_narrow > 0
    assert out.ledger_entry.n_revert > 0
    assert post_rep.over_retention_rate < pre_rep.over_retention_rate
    assert post_rep.overall_contract_acc > pre_rep.overall_contract_acc
    assert post_rep.over_deletion_rate <= 0.20

    # Withdrawing an unused/non-existent source triggers 0-step short-circuit
    out_noop = system.withdraw(
        WithdrawalRequest(request_id="REQ_NOOP", withdrawn_source_id="S99", mode=WithdrawalMode.EPISTEMIC)
    )
    assert out_noop.ledger_entry.skipped_update is True
    assert out_noop.compute.lora_train_steps == 0

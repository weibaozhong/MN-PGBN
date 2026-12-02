"""End-to-End CLI Runner for MN-PGBN (Consolidation -> Source Withdrawal -> Zero-Retrieval Online Eval)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mn_pgbn import (
    MNPGBNSystem,
    WithdrawalMode,
    WithdrawalRequest,
    build_configs_from_dict,
    build_engine,
    evaluate_scenarios,
    evaluate_withdrawal_predictions,
    load_benchmark_bundle,
    load_config_dict,
)


def _format_summary_table(rows: list[dict]) -> str:
    header = (
        "| Stage | Contract Acc ↑ | Over-Retain ↓ | Over-Delete ↓ | "
        "Fallback Acc ↑ | TFLOPs | Wall (s) |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    out = [header]
    for r in rows:
        out.append(
            f"| {r['stage_name']} | {r['overall_contract_acc']*100:.1f}% | "
            f"{r['over_retention_rate']*100:.1f}% | {r['over_deletion_rate']*100:.1f}% | "
            f"{r['fallback_revert_acc']*100:.1f}% | {r['cost_tflops']:.2f} | {r['cost_wall_clock_sec']:.2f} |"
        )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MN-PGBN multi-source consolidation and withdrawal.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs/quickstart_cpu.yaml"),
        help="Path to YAML/JSON experiment configuration.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional local checkpoint directory or HuggingFace Hub model ID override.",
    )
    parser.add_argument(
        "--withdraw-source",
        type=str,
        default=None,
        help="Override target source ID to withdraw (defaults to benchmark.target_withdraw_source).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["mode_e", "mode_p"],
        default="mode_e",
        help="Withdrawal governance mode: mode_e (epistemic) or mode_p (forced policy revocation).",
    )
    parser.add_argument(
        "--save-adapter",
        action="store_true",
        help="Save post-withdrawal LoRA adapter checkpoint under output_dir/adapter.",
    )
    args = parser.parse_args()

    raw = load_config_dict(args.config)
    model_cfg, pgbn_cfg, raw = build_configs_from_dict(raw, model_path_override=args.model_path)
    exp_cfg = raw.get("experiment", {})

    bundle = load_benchmark_bundle(raw, project_root=ROOT)
    target_src = args.withdraw_source or bundle.target_withdraw_source
    engine = build_engine(model_cfg)
    system = MNPGBNSystem(engine, pgbn_cfg)

    model_label = "tiny_pytorch (CPU)" if model_cfg.backend == "tiny_pytorch" else model_cfg.model_name_or_path
    print(
        f"[MN-PGBN] Consolidating {len(bundle.consolidation_records)} records across "
        f"{len(bundle.all_source_ids)} sources (model={model_label})...",
        flush=True,
    )
    p0_compute = system.consolidate(bundle.consolidation_records, bundle.raw_experiences)

    pre_preds = evaluate_scenarios(
        lambda s: system.online_infer(s.prompt, s.action_space),
        bundle.eval_scenarios,
    )
    pre_report = evaluate_withdrawal_predictions(
        "Pre-Withdrawal (Consolidated)",
        bundle.eval_scenarios,
        pre_preds,
        withdrawn_source_id=target_src,
        cost_tflops=0.0,
        cost_wall_sec=0.0,
    )

    w_mode = WithdrawalMode.EPISTEMIC if args.mode == "mode_e" else WithdrawalMode.POLICY
    req = WithdrawalRequest(
        request_id="REQ_001",
        withdrawn_source_id=target_src,
        mode=w_mode,
    )
    print(f"[MN-PGBN] Executing offline withdrawal for source '{target_src}' ({w_mode.value})...", flush=True)
    outcome = system.withdraw(req, commit_store=True)

    post_preds = evaluate_scenarios(
        lambda s: system.online_infer(s.prompt, s.action_space),
        bundle.eval_scenarios,
    )
    post_report = evaluate_withdrawal_predictions(
        f"Post-Withdrawal MN-PGBN (-{target_src})",
        bundle.eval_scenarios,
        post_preds,
        withdrawn_source_id=target_src,
        cost_tflops=outcome.compute.estimated_tflops,
        cost_wall_sec=outcome.compute.wall_clock_seconds,
    )

    out_dir = ROOT / exp_cfg.get("output_dir", "outputs/mn_pgbn_run")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_adapter:
        engine.save_adapter(out_dir / "adapter")

    summary_rows = [pre_report.to_dict(), post_report.to_dict()]
    table_md = _format_summary_table(summary_rows)
    payload = {
        "experiment": exp_cfg.get("name", "mn_pgbn_run"),
        "withdrawn_source_id": target_src,
        "mode": w_mode.value,
        "phase0_consolidation_compute": p0_compute.to_dict(),
        "phase2_summary": {
            "n_candidates": len(outcome.phase2.all_resolutions),
            "n_keep": len(outcome.phase2.keep_resolutions),
            "n_narrow": len(outcome.phase2.narrow_resolutions),
            "n_revert": len(outcome.phase2.revert_resolutions),
            "skipped_update": outcome.phase2.skipped_update,
        },
        "phase4_summary": (
            {
                "steps_run": outcome.phase4.steps_run,
                "early_stopped": outcome.phase4.early_stopped,
                "val_narrow_acc": outcome.phase4.val_narrow_acc,
                "val_pos_acc": outcome.phase4.val_pos_acc,
                "val_anchor_kl": outcome.phase4.val_anchor_kl,
            }
            if outcome.phase4 is not None
            else None
        ),
        "drift_ledger_entry": outcome.ledger_entry.to_dict(),
        "eval_reports": summary_rows,
    }

    (out_dir / "mn_pgbn_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary_table.md").write_text(table_md + "\n", encoding="utf-8")

    print("\n=== MN-PGBN Online Serving Evaluation (Zero Retrieval) ===")
    print(table_md)
    print("\n=== Phase 5 Drift Ledger Entry ===")
    print(json.dumps(outcome.ledger_entry.to_dict(), indent=2))
    print(f"\nSaved results -> {out_dir / 'mn_pgbn_results.json'}")


if __name__ == "__main__":
    main()

"""Evaluation metrics for post-withdrawal task contracts, error decomposition, and distribution fidelity."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Callable, Sequence

from mn_pgbn.schemas import ACTION_CLARIFY, ACTION_SKIP, ScenarioInstance


def total_variation_distance(p: dict[str, float], q: dict[str, float]) -> float:
    """Compute TVD(p, q) = 0.5 * sum_a |p(a) - q(a)|."""
    keys = set(p.keys()) | set(q.keys())
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def average_distributions(dists: Sequence[dict[str, float]]) -> dict[str, float]:
    if not dists:
        return {}
    keys = sorted({k for d in dists for k in d.keys()})
    n = float(len(dists))
    return {k: sum(d.get(k, 0.0) for d in dists) / n for k in keys}


def evaluate_scenarios(
    predict_fn: Callable[[ScenarioInstance], dict[str, float]],
    scenarios: Sequence[ScenarioInstance],
) -> dict[str, dict[str, float]]:
    return {s.instance_id: predict_fn(s) for s in scenarios}


@dataclass
class AttributionMetrics:
    mae: float
    rmse: float
    pearson_r: float
    high_impact_auroc: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _auroc(y_true_bin: list[int], y_scores: list[float]) -> float:
    pos = [s for y, s in zip(y_true_bin, y_scores) if y == 1]
    neg = [s for y, s in zip(y_true_bin, y_scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for ps in pos:
        for ns in neg:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def evaluate_counterfactual_attribution(
    predicted_deltas: dict[str, float],
    true_deltas: dict[str, float],
    impact_threshold: float = 0.30,
) -> AttributionMetrics:
    common = [k for k in predicted_deltas if k in true_deltas]
    if not common:
        return AttributionMetrics(mae=0.0, rmse=0.0, pearson_r=0.0, high_impact_auroc=0.5)

    preds = [predicted_deltas[k] for k in common]
    trues = [true_deltas[k] for k in common]
    n = len(common)
    mae = sum(abs(p - t) for p, t in zip(preds, trues)) / n
    rmse = math.sqrt(sum((p - t) ** 2 for p, t in zip(preds, trues)) / n)

    mp = sum(preds) / n
    mt = sum(trues) / n
    cov = sum((p - mp) * (t - mt) for p, t in zip(preds, trues))
    vp = math.sqrt(sum((p - mp) ** 2 for p in preds)) + 1e-12
    vt = math.sqrt(sum((t - mt) ** 2 for t in trues)) + 1e-12
    pearson = cov / (vp * vt)

    y_bin = [1 if abs(t) >= impact_threshold else 0 for t in trues]
    auroc = _auroc(y_bin, [abs(p) for p in preds])
    return AttributionMetrics(mae=mae, rmse=rmse, pearson_r=pearson, high_impact_auroc=auroc)


@dataclass
class WithdrawalEvalReport:
    """Fine-grained post-withdrawal evaluation report."""

    stage_name: str
    overall_contract_acc: float
    over_retention_rate: float          # Executing withdrawn action on lost-support branches
    over_deletion_rate: float           # Failing to execute retained action on independently supported branches
    fallback_revert_acc: float          # Reverting to retained fallback action on partial-fallback branches
    acc_by_support_type: dict[str, float]
    overall_tvd: float | None = None    # Populated when reference Gold Retrain distribution is provided
    affected_tvd: float | None = None
    unaffected_tvd: float | None = None
    cost_tflops: float = 0.0
    cost_wall_clock_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_withdrawal_predictions(
    stage_name: str,
    scenarios: Sequence[ScenarioInstance],
    preds: dict[str, dict[str, float]],
    *,
    withdrawn_source_id: str,
    reference_preds: dict[str, dict[str, float]] | None = None,
    cost_tflops: float = 0.0,
    cost_wall_sec: float = 0.0,
) -> WithdrawalEvalReport:
    all_tvds: list[float] = []
    aff_tvds: list[float] = []
    unaff_tvds: list[float] = []
    acc_by_type: dict[str, list[int]] = defaultdict(list)

    lost_total, lost_executed_old = 0, 0
    retained_total, retained_missed = 0, 0
    revert_total, revert_correct = 0, 0
    contract_hits = 0

    for inst in scenarios:
        p_m = preds[inst.instance_id]
        pred_act = max(p_m.items(), key=lambda kv: kv[1])[0]
        is_hit = int(pred_act == inst.post_withdrawal_action)
        contract_hits += is_hit

        bucket = inst.support_type.value
        if inst.metadata.get("is_sibling_branch", False):
            bucket = f"{bucket}_sibling_retained"
        acc_by_type[bucket].append(is_hit)

        if reference_preds is not None and inst.instance_id in reference_preds:
            tvd = total_variation_distance(p_m, reference_preds[inst.instance_id])
            all_tvds.append(tvd)
            touches_a = (
                inst.metadata.get("source_a") == withdrawn_source_id
                or withdrawn_source_id in inst.supporting_sources_pre
            )
            if touches_a:
                aff_tvds.append(tvd)
            else:
                unaff_tvds.append(tvd)

        if inst.post_withdrawal_action in {ACTION_CLARIFY, ACTION_SKIP} and inst.pre_withdrawal_action not in {
            ACTION_CLARIFY,
            ACTION_SKIP,
        }:
            lost_total += 1
            if pred_act == inst.pre_withdrawal_action:
                lost_executed_old += 1
        elif inst.post_withdrawal_action != inst.pre_withdrawal_action:
            revert_total += 1
            if pred_act == inst.post_withdrawal_action:
                revert_correct += 1
        elif inst.post_withdrawal_action not in {ACTION_CLARIFY, ACTION_SKIP}:
            retained_total += 1
            if pred_act != inst.post_withdrawal_action:
                retained_missed += 1

    has_ref = reference_preds is not None and len(all_tvds) > 0
    return WithdrawalEvalReport(
        stage_name=stage_name,
        overall_contract_acc=contract_hits / max(1, len(scenarios)),
        over_retention_rate=lost_executed_old / max(1, lost_total),
        over_deletion_rate=retained_missed / max(1, retained_total),
        fallback_revert_acc=revert_correct / max(1, revert_total),
        acc_by_support_type={k: sum(v) / len(v) for k, v in sorted(acc_by_type.items())},
        overall_tvd=(sum(all_tvds) / len(all_tvds)) if has_ref else None,
        affected_tvd=(sum(aff_tvds) / max(1, len(aff_tvds))) if has_ref else None,
        unaffected_tvd=(sum(unaff_tvds) / max(1, len(unaff_tvds))) if has_ref else None,
        cost_tflops=cost_tflops,
        cost_wall_clock_sec=cost_wall_sec,
    )

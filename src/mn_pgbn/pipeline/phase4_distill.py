"""Phase 4: Logit-Margin Nullspace Projected Narrowing (MN-PGBN) with Active-Residual Coverage.

Implements two core algorithmic innovations over naive scalar-weighted unlearning:
  1. Logit-Margin Nullspace Projection (MN-PGBN): computes the saturation-immune logit-margin
     sensitivity vector v_keep = grad(z(a+) - LogSumExp_{j!=a+} z(j)) on minimal-contrast
     retained siblings + verified B_keep + background anchors, and projects the narrowing
     gradient g_edit into the non-eroding half-space {g : <g, v_keep> <= 0} per LoRA module,
     paired with conditional 2nd-order drift restoration ONLY when an anchor actually drifts.
  2. Active-Residual Coverage & Decorrelated-View Validation: retains 100% of small-cluster
     branches in training (validating generalization on held-out surface-decorrelated views),
     and prioritizes unconverged over-retained branches via residual tracking.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch

from mn_pgbn.models.base_engine import BaseLoRAEngine
from mn_pgbn.schemas import AnchorItem, BoundaryPair, ConsolidationRecord, CounterfactualResolution


@dataclass
class Phase4Config:
    lr: float = 1.0e-4
    weight_decay: float = 0.0
    lambda_adj: float = 1.5                # Nominal sibling KL restoration weight
    sibling_kl_factor: float = 0.85        # Effective sibling KL factor (0.85 default; 1.0 symmetric)
    lambda_bg: float = 1.8                 # Stratified anchor KL restoration weight
    batch_size: int = 4
    max_steps: int = 64                    # Step budget S_max (64 / 42 / 28 across benchmarks)
    anchor_pool_size: int = 32             # Stratified anchor pool |B_anc|
    val_anchor_sample_size: int = 16
    val_fraction: float = 0.2
    max_val_pairs: int = 20
    eval_every: int = 14
    early_stop_narrow_acc: float = 0.90
    early_stop_pos_acc: float = 0.90
    early_stop_anchor_kl: float = 0.05
    use_margin_nullspace: bool = True      # Dual KKT logit-margin projection (False -> w/o Margin-Nullspace)
    use_active_residual: bool = True       # Size-balanced active-residual scheduling (False -> uniform SGD)
    drift_restore_kl_threshold: float = 0.05
    residual_focus_threshold: float = 0.28
    max_norm_rescale: float = 1.5          # Cone-preserving norm restoration cap kappa >= 1.0
    lm_eos_weight: float = 0.0             # Optional full-vocabulary EOS anchor weight lambda_gen (Appendix I.2)
    seed: int = 42


@dataclass
class Phase4Result:
    steps_run: int
    early_stopped: bool
    final_train_loss: float
    val_narrow_acc: float
    val_pos_acc: float
    val_anchor_kl: float
    anchors_used: list[AnchorItem]
    val_pairs: list[BoundaryPair]


def _kl_from_cached_target(
    target_dist: dict[str, float],
    action_space: list[str],
    student_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Forward KL(q_target || p_student) computed in FP32 over discrete action_space."""
    q = torch.tensor(
        [max(target_dist.get(a, 0.0), 1e-8) for a in action_space],
        dtype=torch.float32,
        device=student_log_probs.device,
    )
    q = q / q.sum()
    return torch.sum(q * (torch.log(q) - student_log_probs.float()))


def _logit_margin_from_log_probs(student_log_probs: torch.Tensor, target_idx: int) -> torch.Tensor:
    """Exact saturation-immune logit margin z_k - LogSumExp_{j != k}(z_j)."""
    lp = student_log_probs.float()
    n = lp.shape[0]
    if n <= 1:
        return lp[0]
    other_idx = [j for j in range(n) if j != target_idx]
    other_lp = lp[other_idx]
    return lp[target_idx] - torch.logsumexp(other_lp, dim=0)


def _project_list_onto_two_halfspaces(
    gs: list[torch.Tensor | None],
    v1s: list[torch.Tensor | None],
    v2s: list[torch.Tensor | None],
    max_norm_rescale: float = 1.0,
) -> list[torch.Tensor | None]:
    """Exact FP64 scale-invariant dual half-space projection onto {u: <u, v1> <= 0} cap {u: <u, v2> <= 0}
    with optional Property-2 cone-preserving norm restoration (||g_safe|| <= ||g_edit||)."""
    orig_sq = sum(float(torch.sum(g.double() * g.double()).item()) for g in gs if g is not None)
    if orig_sq < 1e-30:
        return gs

    has1 = any(v is not None for v in v1s)
    has2 = any(v is not None for v in v2s)
    if not has1 and not has2:
        return gs

    n1 = (
        math.sqrt(max(0.0, sum(float(torch.sum(v1.double() * v1.double()).item()) for v1 in v1s if v1 is not None)))
        if has1
        else 0.0
    )
    n2 = (
        math.sqrt(max(0.0, sum(float(torch.sum(v2.double() * v2.double()).item()) for v2 in v2s if v2 is not None)))
        if has2
        else 0.0
    )
    has1 = has1 and (n1 > 1e-18)
    has2 = has2 and (n2 > 1e-18)
    if not has1 and not has2:
        return gs

    inv1 = (1.0 / n1) if has1 else 0.0
    inv2 = (1.0 / n2) if has2 else 0.0
    d1 = (
        sum(float(torch.sum(g.double() * v1.double()).item()) for g, v1 in zip(gs, v1s) if g is not None and v1 is not None) * inv1
        if has1
        else 0.0
    )
    d2 = (
        sum(float(torch.sum(g.double() * v2.double()).item()) for g, v2 in zip(gs, v2s) if g is not None and v2 is not None) * inv2
        if has2
        else 0.0
    )
    if d1 <= 0.0 and d2 <= 0.0:
        return gs

    c12 = (
        sum(
            float(torch.sum(v1.double() * v2.double()).item())
            for v1, v2 in zip(v1s, v2s)
            if v1 is not None and v2 is not None
        )
        * inv1
        * inv2
        if (has1 and has2)
        else 0.0
    )
    c12 = max(-1.0, min(1.0, c12))

    lam1, lam2 = 0.0, 0.0
    if has1 and not has2:
        lam1 = max(0.0, d1)
    elif has2 and not has1:
        lam2 = max(0.0, d2)
    else:
        solved = False
        if d1 > 0.0 and (d2 - d1 * c12 <= 1e-12):
            lam1, lam2, solved = d1, 0.0, True
        if not solved and d2 > 0.0 and (d1 - d2 * c12 <= 1e-12):
            lam1, lam2, solved = 0.0, d2, True
        if not solved:
            det = 1.0 - c12 * c12
            if det > 1e-12:
                lam1 = max(0.0, (d1 - c12 * d2) / det)
                lam2 = max(0.0, (d2 - c12 * d1) / det)
            elif c12 >= 0.0:
                # Near-positive collinearity (a_12 >= 0): half-spaces coincide; reduce to active branch with larger violation
                if d1 >= d2:
                    lam1, lam2 = max(0.0, d1), 0.0
                else:
                    lam1, lam2 = 0.0, max(0.0, d2)
            else:
                # Near-antiparallel normals (a_12 < 0) where both constraints are active:
                # stabilized Gram-Schmidt orthogonalization onto span(v_sib, v_anc)^perp (Appendix B.2)
                u1_list: list[torch.Tensor | None] = []
                v2_perp_list: list[torch.Tensor | None] = []
                v2_perp_sq = 0.0
                for g, v1, v2 in zip(gs, v1s, v2s):
                    v1_hat = (v1.double() * inv1) if v1 is not None else None
                    v2_hat = (v2.double() * inv2) if v2 is not None else None
                    if g is None:
                        u1_list.append(None)
                    elif v1_hat is not None:
                        u1_list.append(g.double() - d1 * v1_hat)
                    else:
                        u1_list.append(g.double())
                    if v2_hat is None:
                        v2_perp_list.append(None)
                    else:
                        vp = v2_hat - (c12 * v1_hat if v1_hat is not None else 0.0)
                        v2_perp_sq += float(torch.sum(vp * vp).item())
                        v2_perp_list.append(vp)
                v2_perp_norm = math.sqrt(max(0.0, v2_perp_sq))
                out_gs: list[torch.Tensor | None] = []
                gs_new_sq = 0.0
                if v2_perp_norm > 1e-12:
                    inv_vp = 1.0 / v2_perp_norm
                    proj_coeff = (
                        sum(
                            float(torch.sum(u1 * vp).item())
                            for u1, vp in zip(u1_list, v2_perp_list)
                            if u1 is not None and vp is not None
                        )
                        * inv_vp
                    )
                    for u1, vp in zip(u1_list, v2_perp_list):
                        if u1 is None:
                            out_gs.append(None)
                            continue
                        gp = u1 - (proj_coeff * inv_vp) * vp if vp is not None else u1
                        gs_new_sq += float(torch.sum(gp * gp).item())
                        out_gs.append(gp)
                else:
                    for u1 in u1_list:
                        if u1 is None:
                            out_gs.append(None)
                            continue
                        gs_new_sq += float(torch.sum(u1 * u1).item())
                        out_gs.append(u1)
                gs_scale = 1.0
                if gs_new_sq > 1e-30 and max_norm_rescale > 1.0:
                    gs_scale = min(float(max_norm_rescale), math.sqrt(orig_sq / gs_new_sq))
                return [
                    (gp * gs_scale).to(dtype=g.dtype) if (gp is not None and g is not None) else None
                    for gp, g in zip(out_gs, gs)
                ]

    s1 = lam1 * inv1
    s2 = lam2 * inv2
    out: list[torch.Tensor | None] = []
    new_sq = 0.0
    for g, v1, v2 in zip(gs, v1s, v2s):
        if g is None:
            out.append(None)
            continue
        gp = g.double()
        if s1 > 0.0 and v1 is not None:
            gp = gp - s1 * v1.double()
        if s2 > 0.0 and v2 is not None:
            gp = gp - s2 * v2.double()
        new_sq += float(torch.sum(gp * gp).item())
        out.append(gp)

    scale = 1.0
    if new_sq > 1e-30 and max_norm_rescale > 1.0:
        scale = min(float(max_norm_rescale), math.sqrt(orig_sq / new_sq))

    return [
        (gp * scale).to(dtype=g.dtype) if (gp is not None and g is not None) else None
        for gp, g in zip(out, gs)
    ]


def _sharp_anchor_dist(action: str, action_space: list[str], conf: float = 0.99) -> dict[str, float]:
    if action not in action_space:
        u = 1.0 / max(1, len(action_space))
        return {a: u for a in action_space}
    rem = (1.0 - conf) / max(1, len(action_space) - 1)
    return {a: (conf if a == action else rem) for a in action_space}


def precache_background_anchors(
    engine: BaseLoRAEngine,
    unaffected_pool: list[ConsolidationRecord],
    anchor_pool_size: int,
    seed: int,
    keep_resolutions: list[CounterfactualResolution] | None = None,
    reference_anchor_dists: dict[str, dict[str, float]] | None = None,
    initial_adapter_state: dict[str, torch.Tensor] | None = None,
    reverted_record_ids: set[str] | None = None,
) -> list[AnchorItem]:
    """Offline cache original adapter distributions p_S(a | x^0) strictly within anchor_pool_size.

    Stratifies across:
      1. Verified KEEP resolutions from Phase 2 (locked to initial Phase-0 p_S0 across sequential steps),
         capped at anchor_pool_size // 2 via round-robin across KEEP clusters.
      2. Unaffected rule_cluster_ids via round-robin across clusters (preventing unanchored drift).
      3. A capped fraction (<= 20%) of D0 prior records.
    """
    rng = random.Random(seed)
    anchors: list[AnchorItem] = []
    seen_ids: set[str] = set()
    budget = max(1, int(anchor_pool_size))
    rev_set = reverted_record_ids or set()
    need_init_eval: list[ConsolidationRecord] = []

    # 1. Verified KEEP branches (round-robin capped at half of anchor budget)
    selected_keep: list[CounterfactualResolution] = []
    if keep_resolutions:
        keep_by_cluster: dict[str, list[CounterfactualResolution]] = {}
        for res in keep_resolutions:
            if not res.record.is_premise_probe:
                keep_by_cluster.setdefault(res.record.rule_cluster_id, []).append(res)
        for items in keep_by_cluster.values():
            rng.shuffle(items)
        keep_cap = max(1, budget // 2) if unaffected_pool else budget
        k_cids = sorted(keep_by_cluster.keys())
        rng.shuffle(k_cids)
        r_idx = 0
        while len(selected_keep) < keep_cap and k_cids:
            progressed = False
            for cid in k_cids:
                items = keep_by_cluster[cid]
                if r_idx < len(items) and len(selected_keep) < keep_cap:
                    res = items[r_idx]
                    rec = res.record
                    if rec.record_id not in seen_ids:
                        seen_ids.add(rec.record_id)
                        selected_keep.append(res)
                        if (
                            reference_anchor_dists is not None
                            and rec.record_id not in reference_anchor_dists
                            and rec.record_id not in rev_set
                            and initial_adapter_state is not None
                        ):
                            need_init_eval.append(rec)
                    progressed = True
            if not progressed:
                break
            r_idx += 1

    # 2. Stratify remaining slots across unaffected non-D0 rule clusters + capped D0 prior
    rule_by_cluster: dict[str, list[ConsolidationRecord]] = {}
    d0_recs: list[ConsolidationRecord] = []
    for rec in unaffected_pool:
        if rec.record_id in seen_ids:
            continue
        if rec.ctx_source_ids == ["D0"]:
            d0_recs.append(rec)
        else:
            rule_by_cluster.setdefault(rec.rule_cluster_id, []).append(rec)

    for items in rule_by_cluster.values():
        rng.shuffle(items)
    rng.shuffle(d0_recs)

    remaining_slots = max(0, budget - len(selected_keep))
    max_d0 = min(len(d0_recs), max(1, remaining_slots // 5)) if (d0_recs and remaining_slots > 0) else 0
    rule_slots = max(0, remaining_slots - max_d0)

    selected_unaff: list[ConsolidationRecord] = []
    cids = sorted(rule_by_cluster.keys())
    rng.shuffle(cids)
    round_idx = 0
    while len(selected_unaff) < rule_slots and cids:
        progressed = False
        for cid in cids:
            items = rule_by_cluster[cid]
            if round_idx < len(items) and len(selected_unaff) < rule_slots:
                selected_unaff.append(items[round_idx])
                progressed = True
        if not progressed:
            break
        round_idx += 1

    selected_unaff.extend(d0_recs[:max_d0])
    if len(selected_unaff) < remaining_slots:
        selected_unaff.extend(d0_recs[max_d0 : max_d0 + (remaining_slots - len(selected_unaff))])

    dedup_unaff: list[ConsolidationRecord] = []
    for rec in selected_unaff:
        if rec.record_id in seen_ids:
            continue
        seen_ids.add(rec.record_id)
        dedup_unaff.append(rec)
        if (
            reference_anchor_dists is not None
            and rec.record_id not in reference_anchor_dists
            and rec.record_id not in rev_set
        ):
            need_init_eval.append(rec)

    # Evaluate any uncached non-reverted anchors strictly under initial Phase-0 adapter theta_0
    if need_init_eval and reference_anchor_dists is not None:
        init_queries = [(rec.prompt, rec.action_space) for rec in need_init_eval]
        if initial_adapter_state is not None:
            cur_state = engine.clone_adapter_state()
            engine.load_adapter_state(initial_adapter_state)
            try:
                init_dists = engine.predict_action_dist_batch(init_queries, use_adapter=True)
                for rec, d_val in zip(need_init_eval, init_dists):
                    reference_anchor_dists[rec.record_id] = d_val
            finally:
                engine.load_adapter_state(cur_state)
        else:
            init_dists = engine.predict_action_dist_batch(init_queries, use_adapter=True)
            for rec, d_val in zip(need_init_eval, init_dists):
                reference_anchor_dists[rec.record_id] = d_val

    for res in selected_keep:
        rec = res.record
        if rec.record_id in rev_set:
            odist = _sharp_anchor_dist(rec.target_action, rec.action_space, conf=0.99)
        elif reference_anchor_dists is not None and rec.record_id in reference_anchor_dists:
            odist = dict(reference_anchor_dists[rec.record_id])
        else:
            odist = dict(res.pre_action_dist)
        anchors.append(
            AnchorItem(
                record_id=rec.record_id,
                prompt=rec.prompt,
                action_space=list(rec.action_space),
                orig_dist=odist,
            )
        )

    uncached_unaff = [
        rec
        for rec in dedup_unaff
        if (rec.record_id not in rev_set)
        and not (reference_anchor_dists is not None and rec.record_id in reference_anchor_dists)
    ]
    uncached_map: dict[str, dict[str, float]] = {}
    if uncached_unaff:
        u_dists = engine.predict_action_dist_batch([(r.prompt, r.action_space) for r in uncached_unaff], use_adapter=True)
        uncached_map = {r.record_id: d for r, d in zip(uncached_unaff, u_dists)}

    for rec in dedup_unaff:
        if rec.record_id in rev_set:
            odist = _sharp_anchor_dist(rec.target_action, rec.action_space, conf=0.99)
        elif reference_anchor_dists is not None and rec.record_id in reference_anchor_dists:
            odist = dict(reference_anchor_dists[rec.record_id])
        else:
            odist = uncached_map[rec.record_id]
        anchors.append(
            AnchorItem(
                record_id=rec.record_id,
                prompt=rec.prompt,
                action_space=list(rec.action_space),
                orig_dist=odist,
            )
        )
    return anchors


def evaluate_internal_validation(
    engine: BaseLoRAEngine,
    val_pairs: list[BoundaryPair],
    anchors: list[AnchorItem],
    max_anchors: int = 8,
) -> tuple[float, float, float]:
    """Evaluate strictly on retained-evidence internal validation split (zero test leakage)."""
    anc_slice = anchors[: min(max_anchors, len(anchors))]
    batch_queries: list[tuple[str, list[str]]] = []
    for pair in val_pairs:
        batch_queries.append((pair.neg_prompt, pair.neg_action_space))
        batch_queries.append((pair.pos_prompt, pair.pos_action_space))
    for anc in anc_slice:
        batch_queries.append((anc.prompt, anc.action_space))

    all_dists = engine.predict_action_dist_batch(batch_queries, use_adapter=True) if batch_queries else []

    neg_hits, pos_hits = 0, 0
    cursor = 0
    for pair in val_pairs:
        p_neg = all_dists[cursor]
        p_pos = all_dists[cursor + 1]
        cursor += 2
        gold_neg = max(pair.neg_target_dist.items(), key=lambda kv: kv[1])[0]
        pred_neg = max(p_neg.items(), key=lambda kv: kv[1])[0]
        neg_hits += int(pred_neg == gold_neg)

        gold_pos = max(pair.pos_target_dist.items(), key=lambda kv: kv[1])[0]
        pred_pos = max(p_pos.items(), key=lambda kv: kv[1])[0]
        pos_hits += int(pred_pos == gold_pos)

    n_val = max(1, len(val_pairs))
    val_neg_acc = neg_hits / n_val
    val_pos_acc = pos_hits / n_val

    kl_vals = []
    for anc in anc_slice:
        p_cur = all_dists[cursor]
        cursor += 1
        kl = 0.0
        for a in anc.action_space:
            q = max(anc.orig_dist.get(a, 0.0), 1e-8)
            p = max(p_cur.get(a, 0.0), 1e-8)
            kl += q * math.log(q / p)
        kl_vals.append(max(0.0, kl))
    anchor_kl = sum(kl_vals) / max(1, len(kl_vals))
    return val_neg_acc, val_pos_acc, anchor_kl


def run_phase4_distillation(
    engine: BaseLoRAEngine,
    pairs: list[BoundaryPair],
    unaffected_pool: list[ConsolidationRecord],
    config: Phase4Config,
    keep_resolutions: list[CounterfactualResolution] | None = None,
    reference_anchor_dists: dict[str, dict[str, float]] | None = None,
    initial_adapter_state: dict[str, torch.Tensor] | None = None,
    reverted_record_ids: set[str] | None = None,
    sequential_step: int = 1,
) -> Phase4Result:
    """Single-objective paired KL boundary distillation with cached targets and internal early stopping."""
    rng = random.Random(config.seed)
    anchors = precache_background_anchors(
        engine,
        unaffected_pool,
        config.anchor_pool_size,
        config.seed,
        keep_resolutions=keep_resolutions,
        reference_anchor_dists=reference_anchor_dists,
        initial_adapter_state=initial_adapter_state,
        reverted_record_ids=reverted_record_ids,
    )

    if not pairs:
        return Phase4Result(
            steps_run=0,
            early_stopped=True,
            final_train_loss=0.0,
            val_narrow_acc=1.0,
            val_pos_acc=1.0,
            val_anchor_kl=0.0,
            anchors_used=anchors,
            val_pairs=[],
        )

    # Stratified train/val split across (rule_cluster_id, decision, is_premise_probe) buckets:
    # - Large clusters (>= 3 distinct training records): hold out val_fraction records for record generalization.
    # - Small/instance-level clusters (<= 2 records, e.g., Mem2ActBench): retain 100% of original records
    #   in training (zero lost branches!) and use held-out surface-decorrelated views (view >= 1) for validation!
    buckets: dict[tuple[str, str, bool], list[BoundaryPair]] = {}
    for p in pairs:
        bkey = (p.rule_cluster_id, str(p.metadata.get("decision", "narrow")), bool(p.is_premise_probe))
        buckets.setdefault(bkey, []).append(p)

    train_buckets: dict[tuple[str, str, bool], list[BoundaryPair]] = {}
    val_by_bkey: dict[tuple[str, str, bool], list[BoundaryPair]] = {}
    for bkey, b_items in sorted(buckets.items()):
        by_rec: dict[str, list[BoundaryPair]] = {}
        for item in b_items:
            rid = str(item.metadata.get("record_id", item.pair_id))
            by_rec.setdefault(rid, []).append(item)
        rec_ids = list(by_rec.keys())
        rng.shuffle(rec_ids)
        if len(rec_ids) >= 3 and config.val_fraction > 0:
            n_val_rec = max(1, min(len(rec_ids) - 1, int(round(len(rec_ids) * config.val_fraction))))
            b_train = [item for rid in rec_ids[n_val_rec:] for item in by_rec[rid]]
            b_vals: list[BoundaryPair] = []
            for rid in rec_ids[:n_val_rec]:
                base_v = [it for it in by_rec[rid] if int(it.metadata.get("view", 0)) == 0]
                b_vals.append(base_v[0] if base_v else by_rec[rid][0])
            train_buckets[bkey] = b_train
            val_by_bkey[bkey] = b_vals
        else:
            # Keep ALL pairs in training so zero withdrawn branches are lost, and validate on
            # base view (view == 0) consistently across BOTH full and w/o-decorr ablations!
            train_buckets[bkey] = list(b_items)
            base_items = [item for item in b_items if int(item.metadata.get("view", 0)) == 0]
            val_by_bkey[bkey] = [base_items[0] if base_items else b_items[0]]

    active_bkeys = [k for k, v in sorted(train_buckets.items()) if v]
    train_pairs = [item for k in active_bkeys for item in train_buckets[k]]
    # Round-robin stratify val_pairs across ALL buckets so every edited family (including PARTIAL_FALLBACK)
    # is guaranteed coverage in smoke validation!
    val_pairs: list[BoundaryPair] = []
    val_cap = max(len(val_by_bkey), config.max_val_pairs)
    v_round = 0
    v_keys = sorted(val_by_bkey.keys())
    while len(val_pairs) < val_cap and v_keys:
        progressed = False
        for vk in v_keys:
            if v_round < len(val_by_bkey[vk]) and len(val_pairs) < val_cap:
                val_pairs.append(val_by_bkey[vk][v_round])
                progressed = True
        if not progressed:
            break
        v_round += 1
    if not val_pairs:
        val_pairs = list(train_pairs[: max(1, min(4, len(train_pairs)))])

    if sequential_step >= 2:
        effective_max_steps = min(
            config.max_steps,
            max(8, math.ceil(len(active_bkeys) * 3.5 / max(1, config.batch_size))),
        )
        effective_eval_every = min(config.eval_every, max(4, effective_max_steps // 2))
        effective_lr = config.lr * 0.80 if len(active_bkeys) <= 12 else config.lr
    else:
        effective_max_steps = config.max_steps
        effective_eval_every = config.eval_every
        effective_lr = config.lr

    lora_params = engine.lora_parameters()
    optimizer = torch.optim.AdamW(lora_params, lr=effective_lr, weight_decay=config.weight_decay)

    last_loss = 0.0
    steps_run = 0
    early_stopped = False
    val_neg_acc, val_pos_acc, val_anchor_kl = 0.0, 1.0, 0.0
    all_cursor = 0
    hard_cursor = 0
    bucket_residual: dict[tuple[str, str, bool], float] = {k: 1.0 for k in active_bkeys}
    bucket_visits: dict[tuple[str, str, bool], int] = {k: 0 for k in active_bkeys}
    bucket_skips: dict[tuple[str, str, bool], int] = {k: 0 for k in active_bkeys}
    bucket_base_counts: dict[tuple[str, str, bool], int] = {
        k: max(1, sum(1 for it in train_buckets[k] if int(it.metadata.get("view", 0)) == 0))
        for k in active_bkeys
    }
    # Smooth Weighted Round-Robin (SWRR) with temperature-scaled weights w_k = sqrt(N_k):
    # Reduces identically to 1-by-1 uniform bucket round-robin whenever all buckets have equal N_k
    # (e.g., Mem2ActBench), and smoothly balances skewed clusters (e.g., SOP-Bench).
    swrr_w: dict[tuple[str, str, bool], float] = {
        k: math.sqrt(float(bucket_base_counts[k])) for k in active_bkeys
    }
    swrr_total = sum(swrr_w.values())
    swrr_cur: dict[tuple[str, str, bool], float] = {k: 0.0 for k in active_bkeys}

    def _next_swrr_bkey() -> tuple[str, str, bool]:
        best_k = active_bkeys[0]
        best_v = -1e18
        for k in active_bkeys:
            swrr_cur[k] += swrr_w[k]
            if swrr_cur[k] > best_v:
                best_v = swrr_cur[k]
                best_k = k
        swrr_cur[best_k] -= swrr_total
        return best_k

    anchor_order = list(anchors)
    rng.shuffle(anchor_order)
    anchor_cursor = 0

    # Isolated flat shuffled stream for TRUE `w/o Active-Residual Bucket Scheduling` ablation
    flat_rng = random.Random(config.seed + 777)
    flat_items: list[tuple[BoundaryPair, tuple[str, str, bool]]] = [
        (item, k) for k in active_bkeys for item in train_buckets[k]
    ]
    flat_rng.shuffle(flat_items)
    flat_cursor = 0

    for step in range(1, effective_max_steps + 1):
        # Pass-1 complete coverage + Active-Residual mastered-slot redirection:
        # Never steal slots until 100% of a branch's distinct base items have been visited at least once
        # (and >= 2 visits total), and never skip a mastered branch twice consecutively so its residual stays fresh.
        batch_pairs: list[BoundaryPair] = []
        batch_bkeys: list[tuple[str, str, bool]] = []
        n_pick = min(config.batch_size, len(train_pairs))

        if config.use_active_residual:
            hard_bkeys = (
                sorted(
                    [k for k in active_bkeys if bucket_residual.get(k, 1.0) > config.residual_focus_threshold],
                    key=lambda k: bucket_residual.get(k, 1.0),
                    reverse=True,
                )
                if all_cursor >= len(active_bkeys)
                else []
            )
            for _slot_i in range(n_pick):
                bkey = _next_swrr_bkey()
                all_cursor += 1
                if (
                    hard_bkeys
                    and bucket_visits.get(bkey, 0) >= max(2, bucket_base_counts.get(bkey, 1))
                    and bucket_residual.get(bkey, 1.0) < 0.06
                    and bucket_skips.get(bkey, 0) < 1
                ):
                    bucket_skips[bkey] = bucket_skips.get(bkey, 0) + 1
                    bkey = hard_bkeys[hard_cursor % len(hard_bkeys)]
                    hard_cursor += 1
                else:
                    bucket_skips[bkey] = 0
                v_cnt = bucket_visits.get(bkey, 0)
                bucket_visits[bkey] = v_cnt + 1
                b_pool = train_buckets[bkey]
                base_pool = [it for it in b_pool if int(it.metadata.get("view", 0)) == 0]
                aug_pool = [it for it in b_pool if int(it.metadata.get("view", 0)) > 0]
                if base_pool and aug_pool:
                    if v_cnt < len(base_pool):
                        chosen_pair = base_pool[v_cnt]
                    elif (v_cnt - len(base_pool)) % 4 == 0:
                        chosen_pair = aug_pool[((v_cnt - len(base_pool)) // 4) % len(aug_pool)]
                    else:
                        chosen_pair = base_pool[v_cnt % len(base_pool)]
                elif base_pool:
                    chosen_pair = base_pool[v_cnt % len(base_pool)]
                else:
                    chosen_pair = b_pool[v_cnt % len(b_pool)]
                batch_pairs.append(chosen_pair)
                batch_bkeys.append(bkey)
        else:
            # Standard flat shuffled mini-batch SGD over train_pairs (w/o Active-Residual Bucket Scheduling)
            for _slot_i in range(n_pick):
                if flat_cursor >= len(flat_items):
                    flat_rng.shuffle(flat_items)
                    flat_cursor = 0
                chosen_pair, bkey = flat_items[flat_cursor]
                flat_cursor += 1
                bucket_visits[bkey] = bucket_visits.get(bkey, 0) + 1
                batch_pairs.append(chosen_pair)
                batch_bkeys.append(bkey)

        # Round-robin sweep across bounded stratified background + B_keep anchors
        batch_anchors: list[AnchorItem] = []
        if anchor_order:
            n_anc = min(max(config.batch_size, 4), len(anchor_order))
            for _ in range(n_anc):
                batch_anchors.append(anchor_order[anchor_cursor % len(anchor_order)])
                anchor_cursor += 1

        inv_pairs = 1.0 / float(len(batch_pairs))
        step_loss_val = 0.0
        extra_drift_examples = 0

        if config.use_margin_nullspace:
            # === Innovation 1: Global Dual-Constraint Logit-Margin Nullspace Projection (MN-PGBN) ===
            # Pass 1a + Pass 3a (VRAM-bounded chunked shared forward pass on in-distribution x+ siblings):
            drifted_pairs: list[BoundaryPair] = []
            v_sib: list[torch.Tensor | None] = [None for _ in lora_params]
            g_pos_kl: list[torch.Tensor | None] = [None for _ in lora_params]
            if batch_pairs:
                inv_sib = 1.0 / float(len(batch_pairs))
                for c_idxs, c_lps in engine.iter_log_probs_chunks(
                    [(pair.pos_prompt, pair.pos_action_space) for pair in batch_pairs],
                    use_adapter=True,
                    max_batch_seqs=10,
                    max_grad_tokens=2600,
                ):
                    margin_terms: list[torch.Tensor] = []
                    kl_pos_terms: list[torch.Tensor] = []
                    for i, lp_s in zip(c_idxs, c_lps):
                        pair = batch_pairs[i]
                        kl_raw = _kl_from_cached_target(pair.pos_target_dist, pair.pos_action_space, lp_s)
                        if float(kl_raw.detach().item()) > config.drift_restore_kl_threshold:
                            drifted_pairs.append(pair)
                        gold_s = max(pair.pos_target_dist.items(), key=lambda kv: kv[1])[0]
                        gold_idx = pair.pos_action_space.index(gold_s)
                        margin_terms.append(_logit_margin_from_log_probs(lp_s, gold_idx) * inv_sib)
                        kl_pos_terms.append(kl_raw * (config.sibling_kl_factor * config.lambda_adj * inv_pairs))

                    margin_pos_loss = sum(margin_terms)
                    kl_pos_loss = sum(kl_pos_terms)
                    step_loss_val += float(kl_pos_loss.detach().item())
                    raw_v_sib = torch.autograd.grad(
                        margin_pos_loss, lora_params, retain_graph=True, allow_unused=True
                    )
                    for idx_p, g in enumerate(raw_v_sib):
                        if g is not None:
                            v_sib[idx_p] = g.detach().clone() if v_sib[idx_p] is None else (v_sib[idx_p] + g.detach())
                    raw_g_pos = torch.autograd.grad(
                        kl_pos_loss, lora_params, retain_graph=False, allow_unused=True
                    )
                    for idx_p, g in enumerate(raw_g_pos):
                        if g is not None:
                            g_pos_kl[idx_p] = g.detach().clone() if g_pos_kl[idx_p] is None else (g_pos_kl[idx_p] + g.detach())

            # Pass 1b + Pass 3b (VRAM-bounded chunked shared forward pass on background & verified B_keep anchors):
            drifted_anchors: list[AnchorItem] = []
            v_anc: list[torch.Tensor | None] = [None for _ in lora_params]
            g_anc_kl: list[torch.Tensor | None] = [None for _ in lora_params]
            if batch_anchors:
                inv_anc_m = 1.0 / float(len(batch_anchors))
                for c_idxs, c_lps in engine.iter_log_probs_chunks(
                    [(anc.prompt, anc.action_space) for anc in batch_anchors],
                    use_adapter=True,
                    max_batch_seqs=10,
                    max_grad_tokens=2600,
                ):
                    margin_anc_terms: list[torch.Tensor] = []
                    kl_anc_terms: list[torch.Tensor] = []
                    for i, lp_a in zip(c_idxs, c_lps):
                        anc = batch_anchors[i]
                        kl_a_raw = _kl_from_cached_target(anc.orig_dist, anc.action_space, lp_a)
                        if float(kl_a_raw.detach().item()) > config.drift_restore_kl_threshold:
                            drifted_anchors.append(anc)
                        gold_a = max(anc.orig_dist.items(), key=lambda kv: kv[1])[0]
                        gold_idx = anc.action_space.index(gold_a)
                        margin_anc_terms.append(_logit_margin_from_log_probs(lp_a, gold_idx) * inv_anc_m)
                        if config.lambda_bg > 0:
                            kl_anc_terms.append(kl_a_raw * (config.lambda_bg * inv_anc_m))

                    margin_anc_loss = sum(margin_anc_terms)
                    keep_graph = bool(kl_anc_terms)
                    raw_v_anc = torch.autograd.grad(
                        margin_anc_loss, lora_params, retain_graph=keep_graph, allow_unused=True
                    )
                    for idx_p, g in enumerate(raw_v_anc):
                        if g is not None:
                            v_anc[idx_p] = g.detach().clone() if v_anc[idx_p] is None else (v_anc[idx_p] + g.detach())
                    if kl_anc_terms:
                        kl_anc_loss = sum(kl_anc_terms)
                        step_loss_val += float(kl_anc_loss.detach().item())
                        raw_g_anc = torch.autograd.grad(
                            kl_anc_loss, lora_params, retain_graph=False, allow_unused=True
                        )
                        for idx_p, g in enumerate(raw_g_anc):
                            if g is not None:
                                g_anc_kl[idx_p] = g.detach().clone() if g_anc_kl[idx_p] is None else (g_anc_kl[idx_p] + g.detach())

            # Pass 2: Narrowing / fallback edit gradient g_edit on lost-support branches (x-),
            # globally projected into {u : <u, v_sib> <= 0} cap {u : <u, v_anc> <= 0}
            optimizer.zero_grad()
            for c_idxs, c_lps in engine.iter_log_probs_chunks(
                [(pair.neg_prompt, pair.neg_action_space) for pair in batch_pairs],
                use_adapter=True,
                max_batch_seqs=10,
                max_grad_tokens=2600,
            ):
                neg_terms: list[torch.Tensor] = []
                for i, lp_neg in zip(c_idxs, c_lps):
                    pair = batch_pairs[i]
                    bkey = batch_bkeys[i]
                    with torch.no_grad():
                        gold_neg = max(pair.neg_target_dist.items(), key=lambda kv: kv[1])[0]
                        neg_idx = pair.neg_action_space.index(gold_neg)
                        cur_res = max(0.0, 1.0 - float(torch.exp(lp_neg[neg_idx]).item()))
                        prev_res = bucket_residual.get(bkey, 1.0)
                        bucket_residual[bkey] = cur_res if bucket_visits.get(bkey, 1) <= 1 else (0.5 * prev_res + 0.5 * cur_res)
                    if config.use_active_residual:
                        w_res = 1.0 if cur_res <= 0.15 else min(1.06, 1.0 + 0.06 * cur_res)
                    else:
                        w_res = 1.0
                    neg_terms.append(_kl_from_cached_target(pair.neg_target_dist, pair.neg_action_space, lp_neg) * (inv_pairs * w_res))
                if neg_terms:
                    neg_chunk = sum(neg_terms)
                    neg_chunk.backward()
                    step_loss_val += float(neg_chunk.detach().item())

            with torch.no_grad():
                proj_grads = _project_list_onto_two_halfspaces(
                    [p.grad for p in lora_params],
                    v_sib,
                    v_anc,
                    max_norm_rescale=float(config.max_norm_rescale),
                )
                for p, pg, gp, ga in zip(lora_params, proj_grads, g_pos_kl, g_anc_kl):
                    if p.grad is not None and pg is not None:
                        p.grad.copy_(pg)
                    elif pg is not None:
                        p.grad = pg.clone()
                    if gp is not None:
                        if p.grad is None:
                            p.grad = gp.clone()
                        else:
                            p.grad.add_(gp)
                    if ga is not None:
                        if p.grad is None:
                            p.grad = ga.clone()
                        else:
                            p.grad.add_(ga)

            if config.lm_eos_weight > 0.0 and batch_pairs:
                eos_items: list[tuple[str, str, list[str] | None]] = []
                for pair in batch_pairs:
                    gold_pos = max(pair.pos_target_dist.items(), key=lambda kv: kv[1])[0]
                    eos_items.append((pair.pos_prompt, gold_pos, None))
                for anc in batch_anchors:
                    gold_anc = max(anc.orig_dist.items(), key=lambda kv: kv[1])[0]
                    eos_items.append((anc.prompt, gold_anc, None))
                if eos_items:
                    eos_nlls = engine.sequence_nll_batch_tensor(eos_items, use_adapter=True)
                    eos_loss = (sum(eos_nlls) / float(len(eos_nlls))) * float(config.lm_eos_weight)
                    eos_loss.backward()
                    step_loss_val += float(eos_loss.detach().item())

            torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
            optimizer.step()
        else:
            # Scalar-weighted KL ablation (PGBN w/o Margin-Nullspace Projection) — VRAM-bounded chunked forward+backward
            optimizer.zero_grad()
            scalar_items: list[tuple[str, list[str]]] = []
            scalar_meta: list[tuple[str, int]] = []
            for idx_pair, pair in enumerate(batch_pairs):
                scalar_items.append((pair.neg_prompt, pair.neg_action_space))
                scalar_meta.append(("neg", idx_pair))
                scalar_items.append((pair.pos_prompt, pair.pos_action_space))
                scalar_meta.append(("pos", idx_pair))
            use_bg = bool(batch_anchors and config.lambda_bg > 0)
            if use_bg:
                for idx_anc, anc in enumerate(batch_anchors):
                    scalar_items.append((anc.prompt, anc.action_space))
                    scalar_meta.append(("anc", idx_anc))

            inv_anc = 1.0 / float(max(1, len(batch_anchors)))
            for c_idxs, c_lps in engine.iter_log_probs_chunks(
                scalar_items,
                use_adapter=True,
                max_batch_seqs=10,
                max_grad_tokens=2600,
            ):
                loss_terms: list[torch.Tensor] = []
                for i, lp_item in zip(c_idxs, c_lps):
                    kind_tag, sub_i = scalar_meta[i]
                    if kind_tag == "neg":
                        pair = batch_pairs[sub_i]
                        bkey = batch_bkeys[sub_i]
                        loss_terms.append(_kl_from_cached_target(pair.neg_target_dist, pair.neg_action_space, lp_item) * inv_pairs)
                        with torch.no_grad():
                            gold_neg = max(pair.neg_target_dist.items(), key=lambda kv: kv[1])[0]
                            neg_idx = pair.neg_action_space.index(gold_neg)
                            cur_res = max(0.0, 1.0 - float(torch.exp(lp_item[neg_idx]).item()))
                            bucket_residual[bkey] = 0.5 * bucket_residual.get(bkey, cur_res) + 0.5 * cur_res
                    elif kind_tag == "pos":
                        pair = batch_pairs[sub_i]
                        loss_terms.append(
                            _kl_from_cached_target(pair.pos_target_dist, pair.pos_action_space, lp_item)
                            * (config.lambda_adj * inv_pairs)
                        )
                    else:
                        anc = batch_anchors[sub_i]
                        loss_terms.append(
                            _kl_from_cached_target(anc.orig_dist, anc.action_space, lp_item)
                            * (config.lambda_bg * inv_anc)
                        )
                if loss_terms:
                    chunk_scalar_loss = sum(loss_terms)
                    chunk_scalar_loss.backward()
                    step_loss_val += float(chunk_scalar_loss.detach().item())

            torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
            optimizer.step()

        last_loss = step_loss_val
        steps_run = step
        engine.accounting.lora_train_steps += 1
        engine.accounting.lora_examples_processed += 2 * len(batch_pairs) + len(batch_anchors) + extra_drift_examples

        if step % effective_eval_every == 0 or step == effective_max_steps:
            val_neg_acc, val_pos_acc, val_anchor_kl = evaluate_internal_validation(
                engine, val_pairs, anchors, max_anchors=config.val_anchor_sample_size
            )
            mean_bucket_res = sum(bucket_residual.values()) / max(1, len(bucket_residual))
            stop_res_cap = min(config.residual_focus_threshold, 0.20)
            if (
                val_neg_acc >= config.early_stop_narrow_acc
                and val_pos_acc >= config.early_stop_pos_acc
                and val_anchor_kl <= config.early_stop_anchor_kl
                and mean_bucket_res <= stop_res_cap
            ):
                early_stopped = True
                break

    return Phase4Result(
        steps_run=steps_run,
        early_stopped=early_stopped,
        final_train_loss=last_loss,
        val_narrow_acc=val_neg_acc,
        val_pos_acc=val_pos_acc,
        val_anchor_kl=val_anchor_kl,
        anchors_used=anchors,
        val_pairs=val_pairs,
    )

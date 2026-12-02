"""Phase 4: Logit-Margin Nullspace Projected Narrowing (MN-PGBN) with Active-Residual Scheduling."""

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
    lambda_adj: float = 1.5                # Restoration weight on drifted minimal-contrast siblings
    lambda_bg: float = 1.8                 # Restoration weight on drifted background/KEEP anchors
    batch_size: int = 4
    max_steps: int = 28
    anchor_pool_size: int = 32
    val_anchor_sample_size: int = 16
    val_fraction: float = 0.2
    max_val_pairs: int = 20
    eval_every: int = 14
    early_stop_narrow_acc: float = 0.90
    early_stop_pos_acc: float = 0.90
    early_stop_anchor_kl: float = 0.05
    drift_restore_kl_threshold: float = 0.04
    residual_focus_threshold: float = 0.15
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
    q = torch.tensor(
        [max(target_dist.get(a, 0.0), 1e-8) for a in action_space],
        dtype=torch.float32,
        device=student_log_probs.device,
    )
    q = q / q.sum()
    return torch.sum(q * (torch.log(q) - student_log_probs.float()))


def _logit_margin_from_log_probs(student_log_probs: torch.Tensor, target_idx: int) -> torch.Tensor:
    """Exact saturation-immune logit margin z_k - LogSumExp_{j != k}(z_j) with O(1) gradient norm."""
    lp = student_log_probs.float()
    n = lp.shape[0]
    if n <= 1:
        return lp[0]
    other_idx = [j for j in range(n) if j != target_idx]
    return lp[target_idx] - torch.logsumexp(lp[other_idx], dim=0)


def precache_background_anchors(
    engine: BaseLoRAEngine,
    unaffected_pool: list[ConsolidationRecord],
    anchor_pool_size: int,
    seed: int,
    keep_resolutions: list[CounterfactualResolution] | None = None,
) -> list[AnchorItem]:
    """Stratify pre-cached anchors across verified KEEP branches, unaffected clusters, and D0 prior."""
    rng = random.Random(seed)
    anchors: list[AnchorItem] = []
    seen_ids: set[str] = set()
    budget = max(1, int(anchor_pool_size))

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
        while len(anchors) < keep_cap and k_cids:
            progressed = False
            for cid in k_cids:
                items = keep_by_cluster[cid]
                if r_idx < len(items) and len(anchors) < keep_cap:
                    res = items[r_idx]
                    rec = res.record
                    if rec.record_id not in seen_ids:
                        seen_ids.add(rec.record_id)
                        anchors.append(
                            AnchorItem(
                                record_id=rec.record_id,
                                prompt=rec.prompt,
                                action_space=list(rec.action_space),
                                orig_dist=dict(res.pre_action_dist),
                            )
                        )
                    progressed = True
            if not progressed:
                break
            r_idx += 1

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

    remaining_slots = max(0, budget - len(anchors))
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

    for rec in selected_unaff:
        if rec.record_id in seen_ids:
            continue
        seen_ids.add(rec.record_id)
        orig_dist = engine.predict_action_dist(rec.prompt, rec.action_space, use_adapter=True)
        anchors.append(
            AnchorItem(
                record_id=rec.record_id,
                prompt=rec.prompt,
                action_space=list(rec.action_space),
                orig_dist=orig_dist,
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
    neg_hits, pos_hits = 0, 0
    for pair in val_pairs:
        p_neg = engine.predict_action_dist(pair.neg_prompt, pair.neg_action_space, use_adapter=True)
        gold_neg = max(pair.neg_target_dist.items(), key=lambda kv: kv[1])[0]
        pred_neg = max(p_neg.items(), key=lambda kv: kv[1])[0]
        neg_hits += int(pred_neg == gold_neg)

        p_pos = engine.predict_action_dist(pair.pos_prompt, pair.pos_action_space, use_adapter=True)
        gold_pos = max(pair.pos_target_dist.items(), key=lambda kv: kv[1])[0]
        pred_pos = max(p_pos.items(), key=lambda kv: kv[1])[0]
        pos_hits += int(pred_pos == gold_pos)

    n_val = max(1, len(val_pairs))
    val_neg_acc = neg_hits / n_val
    val_pos_acc = pos_hits / n_val

    kl_vals = []
    for anc in anchors[: min(max_anchors, len(anchors))]:
        p_cur = engine.predict_action_dist(anc.prompt, anc.action_space, use_adapter=True)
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
) -> Phase4Result:
    """Logit-Margin Nullspace Projected Narrowing with conditional 2nd-order drift restoration."""
    rng = random.Random(config.seed)
    anchors = precache_background_anchors(
        engine,
        unaffected_pool,
        config.anchor_pool_size,
        config.seed,
        keep_resolutions=keep_resolutions,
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

    buckets: dict[tuple[str, str, bool], list[BoundaryPair]] = {}
    for p in pairs:
        bkey = (p.rule_cluster_id, str(p.metadata.get("decision", "narrow")), bool(p.is_premise_probe))
        buckets.setdefault(bkey, []).append(p)

    train_buckets: dict[tuple[str, str, bool], list[BoundaryPair]] = {}
    val_pairs: list[BoundaryPair] = []
    for bkey, b_items in sorted(buckets.items()):
        by_rec: dict[str, list[BoundaryPair]] = {}
        for item in b_items:
            rid = str(item.metadata.get("record_id", item.pair_id))
            by_rec.setdefault(rid, []).append(item)
        rec_ids = list(by_rec.keys())
        rng.shuffle(rec_ids)
        if len(rec_ids) >= 3 and config.val_fraction > 0:
            n_val_rec = max(1, min(len(rec_ids) - 1, int(round(len(rec_ids) * config.val_fraction))))
            train_buckets[bkey] = [item for rid in rec_ids[n_val_rec:] for item in by_rec[rid]]
            for rid in rec_ids[:n_val_rec]:
                val_pairs.append(by_rec[rid][0])
        else:
            decorr_views = [item for item in b_items if int(item.metadata.get("view", 0)) > 0]
            if decorr_views and len(b_items) > len(decorr_views):
                held_val = decorr_views[0]
                val_pairs.append(held_val)
                train_buckets[bkey] = [item for item in b_items if item.pair_id != held_val.pair_id]
            else:
                train_buckets[bkey] = list(b_items)
                val_pairs.append(b_items[0])

    active_bkeys = [k for k, v in sorted(train_buckets.items()) if v]
    train_pairs = [item for k in active_bkeys for item in train_buckets[k]]
    if not val_pairs:
        val_pairs = list(train_pairs[: max(1, min(4, len(train_pairs)))])
    elif len(val_pairs) > config.max_val_pairs:
        rng.shuffle(val_pairs)
        val_pairs = val_pairs[: config.max_val_pairs]

    lora_params = engine.lora_parameters()
    optimizer = torch.optim.AdamW(lora_params, lr=config.lr, weight_decay=config.weight_decay)

    last_loss = 0.0
    steps_run = 0
    early_stopped = False
    val_neg_acc, val_pos_acc, val_anchor_kl = 0.0, 1.0, 0.0
    bucket_cursor = 0
    bucket_residual: dict[tuple[str, str, bool], float] = {k: 1.0 for k in active_bkeys}
    anchor_order = list(anchors)
    rng.shuffle(anchor_order)
    anchor_cursor = 0

    for step in range(1, config.max_steps + 1):
        hard_bkeys = [k for k in active_bkeys if bucket_residual.get(k, 1.0) > config.residual_focus_threshold]
        sample_bkeys = hard_bkeys if hard_bkeys else active_bkeys

        batch_pairs: list[BoundaryPair] = []
        batch_bkeys: list[tuple[str, str, bool]] = []
        n_pick = min(config.batch_size, len(train_pairs))
        for _ in range(n_pick):
            bkey = sample_bkeys[bucket_cursor % len(sample_bkeys)]
            bucket_cursor += 1
            batch_pairs.append(rng.choice(train_buckets[bkey]))
            batch_bkeys.append(bkey)

        batch_anchors: list[AnchorItem] = []
        if anchor_order:
            n_anc = min(max(config.batch_size, 4), len(anchor_order))
            for _ in range(n_anc):
                batch_anchors.append(anchor_order[anchor_cursor % len(anchor_order)])
                anchor_cursor += 1

        inv_pairs = 1.0 / float(len(batch_pairs))
        step_loss_val = 0.0
        extra_drift_examples = 0

        # Pass 1: Saturation-immune logit-margin sensitivity vector v_keep + zero-extra-forward drift check
        optimizer.zero_grad()
        keep_items: list[tuple[str, list[str], dict[str, float], bool]] = [
            (pair.pos_prompt, pair.pos_action_space, pair.pos_target_dist, False)
            for pair in batch_pairs
        ]
        for anc in batch_anchors:
            keep_items.append((anc.prompt, anc.action_space, anc.orig_dist, True))

        drifted_items: list[tuple[str, list[str], dict[str, float], float]] = []
        if keep_items:
            inv_keep = 1.0 / float(len(keep_items))
            for k_prompt, k_space, k_target, is_exact_anchor in keep_items:
                lp_k = engine.action_log_probs_tensor(k_prompt, k_space, use_adapter=True)
                gold_k = max(k_target.items(), key=lambda kv: kv[1])[0]
                gold_idx = k_space.index(gold_k)
                margin_k = _logit_margin_from_log_probs(lp_k, gold_idx)
                (margin_k * inv_keep).backward()

                with torch.no_grad():
                    p_gold_cur = float(torch.exp(lp_k[gold_idx]).item())
                    p_gold_tgt = float(k_target.get(gold_k, 0.95))
                    if is_exact_anchor:
                        kl_val = float(_kl_from_cached_target(k_target, k_space, lp_k).item())
                        if kl_val > config.drift_restore_kl_threshold:
                            drifted_items.append((k_prompt, k_space, k_target, config.lambda_bg))
                    elif p_gold_cur < min(p_gold_tgt - 0.04, 0.92):
                        drifted_items.append((k_prompt, k_space, k_target, config.lambda_adj))

            v_keep: list[torch.Tensor | None] = [
                p.grad.detach().clone() if p.grad is not None else None for p in lora_params
            ]
        else:
            v_keep = [None for _ in lora_params]

        # Pass 2: Compute narrowing/fallback edit gradient g_edit & project into non-eroding half-space
        optimizer.zero_grad()
        for pair, bkey in zip(batch_pairs, batch_bkeys):
            lp_neg = engine.action_log_probs_tensor(pair.neg_prompt, pair.neg_action_space, use_adapter=True)
            l_neg = _kl_from_cached_target(pair.neg_target_dist, pair.neg_action_space, lp_neg) * inv_pairs
            l_neg.backward()
            step_loss_val += float(l_neg.item())
            with torch.no_grad():
                gold_neg = max(pair.neg_target_dist.items(), key=lambda kv: kv[1])[0]
                neg_idx = pair.neg_action_space.index(gold_neg)
                bucket_residual[bkey] = max(0.0, 1.0 - float(torch.exp(lp_neg[neg_idx]).item()))

        with torch.no_grad():
            for p, v in zip(lora_params, v_keep):
                if p.grad is None or v is None:
                    continue
                g_f = p.grad.float()
                v_f = v.float()
                dot = float(torch.sum(g_f * v_f).item())
                if dot > 0.0:
                    denom = float(torch.sum(v_f * v_f).item()) + 1e-8
                    p.grad.sub_(v.to(dtype=p.grad.dtype), alpha=(dot / denom))

        # Pass 3: Conditional 2nd-order drift restoration ONLY for anchors/siblings exceeding drift threshold
        if drifted_items:
            inv_drift = 1.0 / float(max(1, len(keep_items)))
            for d_prompt, d_space, d_target, d_weight in drifted_items:
                lp_d = engine.action_log_probs_tensor(d_prompt, d_space, use_adapter=True)
                l_d = _kl_from_cached_target(d_target, d_space, lp_d) * (d_weight * inv_drift)
                l_d.backward()
                step_loss_val += float(l_d.item())
            extra_drift_examples = len(drifted_items)

        torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
        optimizer.step()

        last_loss = step_loss_val
        steps_run = step
        engine.accounting.lora_train_steps += 1
        engine.accounting.lora_examples_processed += 2 * len(batch_pairs) + len(batch_anchors) + extra_drift_examples

        if step % config.eval_every == 0 or step == config.max_steps:
            val_neg_acc, val_pos_acc, val_anchor_kl = evaluate_internal_validation(
                engine, val_pairs, anchors, max_anchors=config.val_anchor_sample_size
            )
            if (
                val_neg_acc >= config.early_stop_narrow_acc
                and val_pos_acc >= config.early_stop_pos_acc
                and val_anchor_kl <= config.early_stop_anchor_kl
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

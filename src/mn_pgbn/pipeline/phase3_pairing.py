"""Phase 3: Three-tier minimal-contrast sibling pairing with bilateral surface de-correlation."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

from mn_pgbn.models.base_engine import BaseLoRAEngine
from mn_pgbn.pipeline.phase1_governance import Phase1Output
from mn_pgbn.pipeline.phase2_counterfactual import Phase2Output
from mn_pgbn.schemas import (
    ACTION_CLARIFY,
    BoundaryPair,
    ConsolidationRecord,
    CounterfactualResolution,
)


@dataclass
class Phase3Config:
    tau_sup: float = 0.70
    use_sibling_pairing: bool = True     # False -> ablation: w/o Sibling Pairing
    use_decorrelation: bool = True       # False -> ablation: w/o Bilateral De-corr
    decorr_views: int = 1                # Deterministic entity-preserving paraphrase views per pair
    top_k_evidence: int = 6
    seed: int = 42


def _make_sharp(action: str, action_space: list[str], conf: float = 0.95) -> dict[str, float]:
    if action not in action_space:
        u = 1.0 / max(1, len(action_space))
        return {a: u for a in action_space}
    rem = (1.0 - conf) / max(1, len(action_space) - 1)
    return {a: (conf if a == action else rem) for a in action_space}


def _resolve_pos_dist(
    engine: BaseLoRAEngine,
    rec: ConsolidationRecord,
    gold_action: str,
    cached_pos_dists: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Sharp in-distribution retained target distribution for sibling anchoring."""
    if cached_pos_dists is not None and rec.record_id in cached_pos_dists:
        d = cached_pos_dists[rec.record_id]
        if max(d.items(), key=lambda kv: kv[1])[0] == gold_action:
            return dict(d)
    return _make_sharp(gold_action, rec.action_space, conf=0.99)


def _find_tier1_natural_sibling(
    engine: BaseLoRAEngine,
    neg_rec: ConsolidationRecord,
    keep_resolutions: list[CounterfactualResolution],
    unaffected_pool: list[ConsolidationRecord],
    cached_embs: dict[str, torch.Tensor],
    pair_idx: int = 0,
    used_pos_rids: set[str] | None = None,
    cached_pos_dists: dict[str, dict[str, float]] | None = None,
) -> tuple[str, dict[str, float], list[str], str] | None:
    """Tier 1: Match an existing natural retained sibling from the same rule cluster or same subject entity."""
    # 1a. Check high-confidence multi-source B_keep records from same rule cluster & matching probe type
    cluster_keep = [
        res
        for res in keep_resolutions
        if res.record.rule_cluster_id == neg_rec.rule_cluster_id
        and res.record.is_premise_probe == neg_rec.is_premise_probe
        and res.record.premise_slots != neg_rec.premise_slots
        and len(res.record.ctx_source_ids) >= 2
    ]
    if cluster_keep:
        picked = cluster_keep[pair_idx % len(cluster_keep)]
        cand = picked.record
        gold_k = max(picked.cf_target_dist.items(), key=lambda kv: kv[1])[0]
        if used_pos_rids is not None:
            used_pos_rids.add(cand.record_id)
        return (
            cand.prompt,
            _resolve_pos_dist(engine, cand, gold_k, cached_pos_dists),
            list(cand.action_space),
            cand.entity,
        )

    # 1b. Check unaffected pool from same rule cluster
    cluster_unaff = [
        cand
        for cand in unaffected_pool
        if cand.rule_cluster_id == neg_rec.rule_cluster_id
        and cand.tool_schema == neg_rec.tool_schema
        and not neg_rec.is_premise_probe
        and cand.premise_slots != neg_rec.premise_slots
        and cand.target_action == neg_rec.target_action
    ]
    if cluster_unaff:
        cand = cluster_unaff[pair_idx % len(cluster_unaff)]
        if used_pos_rids is not None:
            used_pos_rids.add(cand.record_id)
        return (
            cand.prompt,
            _resolve_pos_dist(engine, cand, cand.target_action, cached_pos_dists),
            list(cand.action_space),
            cand.entity,
        )

    # 1c. Same-subject entity retained sibling: prioritize zero-error unaffected_pool first, then verified multi-source B_keep
    if neg_rec.entity and not neg_rec.is_premise_probe:
        entity_matches: list[tuple[ConsolidationRecord, str]] = []
        seen_rids: set[str] = set()
        for cand in unaffected_pool:
            if (
                cand.entity == neg_rec.entity
                and cand.rule_cluster_id != neg_rec.rule_cluster_id
                and not cand.is_premise_probe
                and cand.ctx_source_ids != ["D0"]
                and cand.target_action != ACTION_CLARIFY
                and cand.record_id not in seen_rids
            ):
                seen_rids.add(cand.record_id)
                entity_matches.append((cand, cand.target_action))
        for res in keep_resolutions:
            cand = res.record
            gold_k, gold_p = max(res.cf_target_dist.items(), key=lambda kv: kv[1])
            if (
                cand.entity == neg_rec.entity
                and cand.rule_cluster_id != neg_rec.rule_cluster_id
                and not cand.is_premise_probe
                and cand.ctx_source_ids != ["D0"]
                and len(cand.ctx_source_ids) >= 2
                and gold_k != ACTION_CLARIFY
                and gold_p >= 0.88
                and cand.record_id not in seen_rids
            ):
                seen_rids.add(cand.record_id)
                entity_matches.append((cand, gold_k))
        if entity_matches:
            unused = (
                [(c, g) for c, g in entity_matches if c.record_id not in used_pos_rids]
                if used_pos_rids is not None
                else []
            )
            chosen_c, chosen_g = unused[0] if unused else entity_matches[pair_idx % len(entity_matches)]
            if used_pos_rids is not None:
                used_pos_rids.add(chosen_c.record_id)
            chosen_d = _resolve_pos_dist(engine, chosen_c, chosen_g, cached_pos_dists)
            return chosen_c.prompt, chosen_d, list(chosen_c.action_space), chosen_c.entity

    return None


def _find_tier3_same_tool_neighbor(
    engine: BaseLoRAEngine,
    neg_rec: ConsolidationRecord,
    keep_resolutions: list[CounterfactualResolution],
    unaffected_pool: list[ConsolidationRecord],
    cached_embs: dict[str, torch.Tensor],
    pair_idx: int = 0,
    used_pos_rids: set[str] | None = None,
    cached_pos_dists: dict[str, dict[str, float]] | None = None,
) -> tuple[str, dict[str, float], list[str], str] | None:
    """Tier 3: Retrieve closest unused semantic retained neighbor sharing tool_schema (zero false-positive B_keep)."""
    cand_entries: list[tuple[ConsolidationRecord, str]] = []
    seen_rids: set[str] = set()

    # Prioritize clean unaffected_pool records (guaranteed zero withdrawn-source contamination)
    for r in unaffected_pool:
        if (
            r.tool_schema == neg_rec.tool_schema
            and r.ctx_source_ids != ["D0"]
            and r.target_action != ACTION_CLARIFY
            and r.record_id not in seen_rids
        ):
            seen_rids.add(r.record_id)
            cand_entries.append((r, r.target_action))

    # Admit B_keep records ONLY when multi-source provenance (len >= 2) and high teacher confidence (>= 0.90) hold
    for res in keep_resolutions:
        r = res.record
        gold_k, gold_p = max(res.cf_target_dist.items(), key=lambda kv: kv[1])
        if (
            r.tool_schema == neg_rec.tool_schema
            and not r.is_premise_probe
            and r.ctx_source_ids != ["D0"]
            and len(r.ctx_source_ids) >= 2
            and gold_k != ACTION_CLARIFY
            and gold_p >= 0.90
            and r.record_id not in seen_rids
        ):
            seen_rids.add(r.record_id)
            cand_entries.append((r, gold_k))

    if not cand_entries:
        for r in unaffected_pool:
            if r.ctx_source_ids != ["D0"]:
                cand_entries.append((r, r.target_action))
    if not cand_entries:
        for r in unaffected_pool:
            cand_entries.append((r, r.target_action))
    if not cand_entries:
        return None

    neg_h = engine.hidden_representation(neg_rec.prompt, use_adapter=False)
    scored: list[tuple[float, ConsolidationRecord, str]] = []
    by_cluster: dict[str, list[tuple[ConsolidationRecord, str]]] = {}
    for rec_c, gold_c in cand_entries:
        by_cluster.setdefault(rec_c.rule_cluster_id, []).append((rec_c, gold_c))
    eval_cands: list[tuple[ConsolidationRecord, str]] = []
    r_round = 0
    c_keys = sorted(by_cluster.keys())
    while len(eval_cands) < 128 and c_keys:
        progressed = False
        for ck in c_keys:
            if r_round < len(by_cluster[ck]) and len(eval_cands) < 128:
                eval_cands.append(by_cluster[ck][r_round])
                progressed = True
        if not progressed:
            break
        r_round += 1

    for cand, gold_c in eval_cands:
        if cand.record_id not in cached_embs:
            cached_embs[cand.record_id] = engine.hidden_representation(cand.prompt, use_adapter=False)
        sim = float(torch.dot(neg_h, cached_embs[cand.record_id]).item())
        scored.append((sim, cand, gold_c))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_sim = scored[0][0]
    # Greedy nearest unused sibling within similarity band: preserves both minimal-contrast closeness
    # AND full instance diversity across the retained pool!
    chosen_rec: ConsolidationRecord | None = None
    chosen_gold: str | None = None
    if used_pos_rids is not None:
        for sim, cand, gold_c in scored:
            if sim < top_sim - 0.25:
                break
            if cand.record_id not in used_pos_rids:
                chosen_rec, chosen_gold = cand, gold_c
                break
    if chosen_rec is None or chosen_gold is None:
        band = [(cand, gold_c) for sim, cand, gold_c in scored if sim >= top_sim - 0.20] or [
            (scored[0][1], scored[0][2])
        ]
        chosen_rec, chosen_gold = band[pair_idx % len(band)]
    if used_pos_rids is not None:
        used_pos_rids.add(chosen_rec.record_id)
    chosen_dist = _resolve_pos_dist(engine, chosen_rec, chosen_gold, cached_pos_dists)
    return (
        chosen_rec.prompt,
        chosen_dist,
        list(chosen_rec.action_space),
        chosen_rec.entity,
    )


def run_phase3_pairing(
    engine: BaseLoRAEngine,
    phase1: Phase1Output,
    phase2: Phase2Output,
    config: Phase3Config,
) -> list[BoundaryPair]:
    """Build de-correlated minimal-contrast boundary pairs (x-, x+) for Phase 4 distillation."""
    rng = random.Random(config.seed)
    active_edits = phase2.narrow_resolutions + phase2.revert_resolutions
    if not active_edits:
        return []

    pairs: list[BoundaryPair] = []
    cached_embs: dict[str, torch.Tensor] = {}
    cached_pos_dists: dict[str, dict[str, float]] = {}
    used_pos_rids: set[str] = set()
    view_counter = 0

    for idx, edit in enumerate(active_edits):
        neg_rec = edit.record
        tier = 1
        pos_tuple: tuple[str, dict[str, float], list[str], str] | None = None

        if not config.use_sibling_pairing:
            # Ablation: pair x- with a random unaffected retain record instead of minimal sibling
            pool = [r for r in phase1.unaffected_pool if r.ctx_source_ids != ["D0"]] or phase1.unaffected_pool
            if pool:
                rand_rec = rng.choice(pool)
                pos_tuple = (
                    rand_rec.prompt,
                    _make_sharp(rand_rec.target_action, rand_rec.action_space, conf=0.95),
                    list(rand_rec.action_space),
                    rand_rec.entity,
                )
                tier = 0
        else:
            # Tier 1: Natural retained sibling in same rule cluster or same subject entity
            pos_tuple = _find_tier1_natural_sibling(
                engine,
                neg_rec,
                phase2.keep_resolutions,
                phase1.unaffected_pool,
                cached_embs,
                pair_idx=idx,
                used_pos_rids=used_pos_rids,
                cached_pos_dists=cached_pos_dists,
            )
            tier = 1

            # Tier 2: Frozen 7B minimal condition flip conditioned on S_-A + strict verification
            if pos_tuple is None:
                evid = phase2.retriever.retrieve(
                    query_text=neg_rec.prompt,
                    tool_schema=neg_rec.tool_schema,
                    rule_cluster_id=neg_rec.rule_cluster_id,
                    premise_slots=neg_rec.premise_slots,
                    top_k=config.top_k_evidence,
                )
                has_tier2_support = any(
                    e.kind in {"rule", "premise_rule"}
                    and (
                        (e.output_action == neg_rec.target_action)
                        or (neg_rec.is_premise_probe and e.kind == "premise_rule")
                    )
                    for e in evid
                )
                flipped = (
                    engine.generate_flipped_sibling_prompt(
                        neg_rec.prompt,
                        neg_rec.premise_slots,
                        evid,
                        seed=config.seed + idx,
                    )
                    if has_tier2_support
                    else None
                )
                if flipped is not None:
                    flip_prompt, _flip_slots = flipped
                    q_pos = engine.predict_action_dist(
                        flip_prompt,
                        neg_rec.action_space,
                        context_evidence=evid,
                        use_adapter=False,
                    )
                    best_exec = max(
                        ((a, p) for a, p in q_pos.items() if a != ACTION_CLARIFY),
                        key=lambda kv: kv[1],
                        default=("", 0.0),
                    )
                    if q_pos.get(neg_rec.target_action, 0.0) >= config.tau_sup or best_exec[1] >= config.tau_sup:
                        pos_tuple = (flip_prompt, q_pos, list(neg_rec.action_space), f"ORG_FLIP_{idx:04d}")
                        tier = 2

            # Tier 3: Closest unused semantic retained sibling sharing the same tool_schema
            if pos_tuple is None:
                pos_tuple = _find_tier3_same_tool_neighbor(
                    engine,
                    neg_rec,
                    phase2.keep_resolutions,
                    phase1.unaffected_pool,
                    cached_embs,
                    pair_idx=idx,
                    used_pos_rids=used_pos_rids,
                    cached_pos_dists=cached_pos_dists,
                )
                tier = 3

        if pos_tuple is None:
            continue

        pos_prompt, pos_dist, pos_space, pos_entity = pos_tuple

        # Emit base pair
        pairs.append(
            BoundaryPair(
                pair_id=f"PAIR_{idx:04d}_v0",
                rule_cluster_id=neg_rec.rule_cluster_id,
                tool_schema=neg_rec.tool_schema,
                tier=tier,
                neg_prompt=neg_rec.prompt,
                neg_target_dist=dict(edit.cf_target_dist),
                neg_action_space=list(neg_rec.action_space),
                pos_prompt=pos_prompt,
                pos_target_dist=dict(pos_dist),
                pos_action_space=list(pos_space),
                is_premise_probe=neg_rec.is_premise_probe,
                metadata={
                    "view": 0,
                    "record_id": neg_rec.record_id,
                    "decision": edit.decision.value,
                    "target_action": edit.target_action,
                },
            )
        )

        # Bilateral surface de-correlation: independently rewrite BOTH x- and x+ with fresh entities
        # so LoRA cannot cheat by separating "original phrasing" from "synthesized phrasing".
        if config.use_decorrelation and config.decorr_views > 0:
            for v in range(1, config.decorr_views + 1):
                view_counter += 1
                neg_p_rewritten = engine.paraphrase_prompt(
                    neg_rec.prompt, neg_rec.entity, seed=config.seed + view_counter * 17 + 1
                )
                pos_p_rewritten = engine.paraphrase_prompt(
                    pos_prompt, pos_entity, seed=config.seed + view_counter * 17 + 2
                )
                pairs.append(
                    BoundaryPair(
                        pair_id=f"PAIR_{idx:04d}_v{v}",
                        rule_cluster_id=neg_rec.rule_cluster_id,
                        tool_schema=neg_rec.tool_schema,
                        tier=tier,
                        neg_prompt=neg_p_rewritten,
                        neg_target_dist=dict(edit.cf_target_dist),
                        neg_action_space=list(neg_rec.action_space),
                        pos_prompt=pos_p_rewritten,
                        pos_target_dist=dict(pos_dist),
                        pos_action_space=list(pos_space),
                        is_premise_probe=neg_rec.is_premise_probe,
                        metadata={
                            "view": v,
                            "record_id": neg_rec.record_id,
                            "decision": edit.decision.value,
                            "target_action": edit.target_action,
                        },
                    )
                )

    return pairs

"""Phase 3: Three-tier minimal-contrast sibling pairing with bilateral surface de-correlation."""

from __future__ import annotations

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
    decorr_views: int = 1                # Independent bilateral paraphrase views per pair
    top_k_evidence: int = 8
    seed: int = 42


def _make_sharp(action: str, action_space: list[str], conf: float = 0.95) -> dict[str, float]:
    if action not in action_space:
        u = 1.0 / max(1, len(action_space))
        return {a: u for a in action_space}
    rem = (1.0 - conf) / max(1, len(action_space) - 1)
    return {a: (conf if a == action else rem) for a in action_space}


def _find_tier1_natural_sibling(
    neg_rec: ConsolidationRecord,
    keep_resolutions: list[CounterfactualResolution],
    unaffected_pool: list[ConsolidationRecord],
    pair_idx: int = 0,
) -> tuple[str, dict[str, float], list[str], str] | None:
    """Tier 1: Match a natural retained sibling from the same rule cluster or same subject entity."""
    cluster_keep = [
        res
        for res in keep_resolutions
        if res.record.rule_cluster_id == neg_rec.rule_cluster_id
        and res.record.is_premise_probe == neg_rec.is_premise_probe
        and res.record.premise_slots != neg_rec.premise_slots
    ]
    if cluster_keep:
        picked = cluster_keep[pair_idx % len(cluster_keep)]
        cand = picked.record
        return cand.prompt, dict(picked.cf_target_dist), list(cand.action_space), cand.entity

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
        return (
            cand.prompt,
            _make_sharp(cand.target_action, cand.action_space, conf=0.95),
            list(cand.action_space),
            cand.entity,
        )

    if neg_rec.entity and not neg_rec.is_premise_probe:
        entity_matches: list[tuple[str, dict[str, float], list[str], str]] = []
        seen_rids: set[str] = set()
        for res in keep_resolutions:
            cand = res.record
            gold_k = max(res.cf_target_dist.items(), key=lambda kv: kv[1])[0]
            if (
                cand.entity == neg_rec.entity
                and cand.rule_cluster_id != neg_rec.rule_cluster_id
                and not cand.is_premise_probe
                and cand.ctx_source_ids != ["D0"]
                and gold_k != ACTION_CLARIFY
                and cand.record_id not in seen_rids
            ):
                seen_rids.add(cand.record_id)
                entity_matches.append((cand.prompt, dict(res.cf_target_dist), list(cand.action_space), cand.entity))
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
                entity_matches.append(
                    (
                        cand.prompt,
                        _make_sharp(cand.target_action, cand.action_space, conf=0.95),
                        list(cand.action_space),
                        cand.entity,
                    )
                )
        if entity_matches:
            return entity_matches[pair_idx % len(entity_matches)]

    return None


def _find_tier3_same_tool_neighbor(
    engine: BaseLoRAEngine,
    neg_rec: ConsolidationRecord,
    keep_resolutions: list[CounterfactualResolution],
    unaffected_pool: list[ConsolidationRecord],
    cached_embs: dict[str, torch.Tensor],
    pair_idx: int = 0,
) -> tuple[str, dict[str, float], list[str], str] | None:
    """Tier 3: Retrieve closest semantic retained neighbor(s) sharing the same tool_schema."""
    cand_entries: list[tuple[ConsolidationRecord, dict[str, float]]] = []
    seen_rids: set[str] = set()

    for res in keep_resolutions:
        r = res.record
        gold_k = max(res.cf_target_dist.items(), key=lambda kv: kv[1])[0]
        if (
            r.tool_schema == neg_rec.tool_schema
            and not r.is_premise_probe
            and r.ctx_source_ids != ["D0"]
            and gold_k != ACTION_CLARIFY
            and r.record_id not in seen_rids
        ):
            seen_rids.add(r.record_id)
            cand_entries.append((r, dict(res.cf_target_dist)))

    for r in unaffected_pool:
        if (
            r.tool_schema == neg_rec.tool_schema
            and r.ctx_source_ids != ["D0"]
            and r.target_action != ACTION_CLARIFY
            and r.record_id not in seen_rids
        ):
            seen_rids.add(r.record_id)
            cand_entries.append((r, _make_sharp(r.target_action, r.action_space, conf=0.95)))

    if not cand_entries:
        for r in unaffected_pool:
            if r.ctx_source_ids != ["D0"]:
                cand_entries.append((r, _make_sharp(r.target_action, r.action_space, conf=0.95)))
    if not cand_entries:
        for r in unaffected_pool:
            cand_entries.append((r, _make_sharp(r.target_action, r.action_space, conf=0.95)))
    if not cand_entries:
        return None

    neg_h = engine.hidden_representation(neg_rec.prompt, use_adapter=False)
    by_cluster: dict[str, list[tuple[ConsolidationRecord, dict[str, float]]]] = {}
    for rec_c, dist_c in cand_entries:
        by_cluster.setdefault(rec_c.rule_cluster_id, []).append((rec_c, dist_c))

    eval_cands: list[tuple[ConsolidationRecord, dict[str, float]]] = []
    r_round = 0
    c_keys = sorted(by_cluster.keys())
    while len(eval_cands) < 96 and c_keys:
        progressed = False
        for ck in c_keys:
            if r_round < len(by_cluster[ck]) and len(eval_cands) < 96:
                eval_cands.append(by_cluster[ck][r_round])
                progressed = True
        if not progressed:
            break
        r_round += 1

    scored: list[tuple[float, ConsolidationRecord, dict[str, float]]] = []
    for cand, c_dist in eval_cands:
        if cand.record_id not in cached_embs:
            cached_embs[cand.record_id] = engine.hidden_representation(cand.prompt, use_adapter=False)
        sim = float(torch.dot(neg_h, cached_embs[cand.record_id]).item())
        scored.append((sim, cand, c_dist))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_sim = scored[0][0]
    top_cluster_picks: list[tuple[ConsolidationRecord, dict[str, float]]] = []
    picked_clusters: set[str] = set()
    for sim, cand, c_dist in scored:
        if len(top_cluster_picks) >= 3:
            break
        if cand.rule_cluster_id in picked_clusters:
            continue
        if len(top_cluster_picks) == 0 or sim >= top_sim - 0.15:
            picked_clusters.add(cand.rule_cluster_id)
            top_cluster_picks.append((cand, c_dist))

    chosen_rec, chosen_dist = top_cluster_picks[pair_idx % len(top_cluster_picks)]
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
    """Construct minimal-contrast boundary pairs (x-, x+) with bilateral surface de-correlation."""
    active_edits = phase2.narrow_resolutions + phase2.revert_resolutions
    if not active_edits:
        return []

    pairs: list[BoundaryPair] = []
    cached_embs: dict[str, torch.Tensor] = {}
    view_counter = 0

    for idx, edit in enumerate(active_edits):
        neg_rec = edit.record
        pos_tuple = _find_tier1_natural_sibling(
            neg_rec, phase2.keep_resolutions, phase1.unaffected_pool, pair_idx=idx
        )
        tier = 1

        # Tier 2: Minimal condition flip guarded strictly to structured attribute rules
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

        # Tier 3: Closest semantic retained sibling(s) sharing the same tool_schema
        if pos_tuple is None:
            pos_tuple = _find_tier3_same_tool_neighbor(
                engine, neg_rec, phase2.keep_resolutions, phase1.unaffected_pool, cached_embs, pair_idx=idx
            )
            tier = 3

        if pos_tuple is None:
            continue

        pos_prompt, pos_dist, pos_space, pos_entity = pos_tuple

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

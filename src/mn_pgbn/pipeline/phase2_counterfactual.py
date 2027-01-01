"""Phase 2: Cross-hop premise probe expansion + recall-first retrieval + 7B self-consistent counterfactual resolution."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from mn_pgbn.provenance import HybridEvidenceRetriever
from mn_pgbn.models.base_engine import BaseLoRAEngine
from mn_pgbn.pipeline.phase1_governance import Phase1Output
from mn_pgbn.schemas import (
    ACTION_CLARIFY,
    ACTION_SKIP,
    BranchDecision,
    ConsolidationRecord,
    CounterfactualResolution,
    SourceExperience,
)


@dataclass
class Phase2Config:
    tau_sup: float = 0.70               # Independent support sufficiency threshold
    tau_low: float = 0.28               # Lost-support upper threshold
    gamma_min: float = 0.66             # Minimum permutation agreement floor
    num_permutations: int = 2           # K_perm self-consistency passes over evidence ordering
    top_k_initial: int = 6              # Recall-first hybrid retrieval window
    top_k_expanded: int = 12            # Expanded recall window for uncertain band
    fast_accept_conf: float = 0.85      # Adaptive early-exit confidence threshold on decisive pass-1
    use_equiv_class_dedup: bool = True  # Deduplicate counterfactual verification by canonical branch signature
    equiv_consensus_k: int = 3          # Majority-vote consensus representatives for multi-entity policy families
    include_premise_probes: bool = False
    use_oracle_resolver: bool = False
    seed: int = 42


@dataclass
class Phase2Output:
    keep_resolutions: list[CounterfactualResolution]
    narrow_resolutions: list[CounterfactualResolution]
    revert_resolutions: list[CounterfactualResolution]
    all_resolutions: list[CounterfactualResolution]
    skipped_update: bool
    retriever: HybridEvidenceRetriever


def _make_sharp_dist(target: str, action_space: list[str], conf: float = 0.96) -> dict[str, float]:
    if target not in action_space:
        u = 1.0 / max(1, len(action_space))
        return {a: u for a in action_space}
    rem = (1.0 - conf) / max(1, len(action_space) - 1)
    return {a: (conf if a == target else rem) for a in action_space}


def _expand_premise_probes(
    candidates: list[ConsolidationRecord], include_premise_probes: bool
) -> list[ConsolidationRecord]:
    """Expand multi-source records with explicit intermediate premise probes (X -> T)."""
    expanded: list[ConsolidationRecord] = []
    seen_probes: set[tuple[str, str]] = set()
    for rec in candidates:
        expanded.append(rec)
        if (
            include_premise_probes
            and len(rec.ctx_source_ids) >= 2
            and rec.intermediate_premise_prompt
            and rec.intermediate_premise_target
        ):
            probe_key = (rec.rule_cluster_id, rec.intermediate_premise_prompt)
            if probe_key in seen_probes:
                continue
            seen_probes.add(probe_key)
            prem_space = [rec.intermediate_premise_target, ACTION_CLARIFY]
            if len(set(prem_space)) == 1:
                prem_space = [ACTION_CLARIFY, "flag_true:NONE"]
            expanded.append(
                ConsolidationRecord(
                    record_id=f"{rec.record_id}__PREM",
                    rule_cluster_id=rec.rule_cluster_id,
                    tool_schema=rec.tool_schema,
                    ctx_source_ids=list(rec.ctx_source_ids),
                    premise_slots=dict(rec.premise_slots),
                    prompt=rec.intermediate_premise_prompt,
                    target_action=rec.intermediate_premise_target,
                    action_space=prem_space,
                    entity=rec.entity,
                    support_type_oracle=rec.support_type_oracle,
                    is_derived_from_single=False,
                    is_premise_probe=True,
                    metadata=dict(rec.metadata),
                )
            )
    return expanded


def _branch_equiv_key(rec: ConsolidationRecord) -> tuple:
    """Canonical provenance equivalence-class key invariant to surface paraphrase views & ticket IDs.

    In the provenance semiring, counterfactual support Supp(S_-A |- r) depends on the canonical
    logical branch signature (rule_cluster_id, tool_schema, premise_slots, target_action, is_probe).
    When an equivalence class spans multiple distinct natural-language entities (e.g., heterogeneous
    enterprise tickets sharing one policy rule in tau2-bench), Phase 2 resolves up to
    `equiv_consensus_k` representative instances and takes a majority-vote consensus!
    """
    slots_key = tuple(sorted((str(k), str(v)) for k, v in rec.premise_slots.items()))
    return (
        rec.rule_cluster_id,
        rec.tool_schema,
        slots_key,
        rec.target_action,
        bool(rec.is_premise_probe),
    )


def _project_cf_dist_to_space(
    decision: BranchDecision,
    chosen_act: str,
    src_dist: dict[str, float],
    target_space: list[str],
) -> tuple[str, dict[str, float]]:
    """Map a cached equivalence-class counterfactual distribution cleanly onto another view's action_space."""
    if chosen_act in target_space:
        conf = max(0.75, min(0.97, float(src_dist.get(chosen_act, 0.94))))
        return chosen_act, _make_sharp_dist(chosen_act, target_space, conf=conf)
    if decision == BranchDecision.NARROW:
        stop_act = ACTION_CLARIFY if ACTION_CLARIFY in target_space else target_space[-1]
        return stop_act, _make_sharp_dist(stop_act, target_space, conf=0.95)
    # Fallback uniform re-normalization over overlapping actions
    mapped = {a: max(src_dist.get(a, 0.0), 1e-6) for a in target_space}
    s = sum(mapped.values())
    mapped = {a: v / s for a, v in mapped.items()}
    best_a = max(mapped.items(), key=lambda kv: kv[1])[0]
    return best_a, mapped


def _query_self_consistent_teacher(
    engine: BaseLoRAEngine,
    rec: ConsolidationRecord,
    evidence: list[SourceExperience],
    num_permutations: int,
    rng: random.Random,
    fast_accept_conf: float = 0.85,
) -> tuple[dict[str, float], float]:
    """Adaptive self-consistency over evidence orderings with decisive pass-1 early exit."""
    non_d0 = [e for e in evidence if e.source_id != "D0"]
    k_runs = max(1, num_permutations if len(non_d0) > 1 else 1)
    first_dist = engine.predict_action_dist(
        rec.prompt,
        rec.action_space,
        context_evidence=list(evidence),
        use_adapter=False,
    )
    first_top_act, first_top_p = max(first_dist.items(), key=lambda kv: kv[1])
    if k_runs == 1 or first_top_p >= fast_accept_conf:
        return first_dist, 1.0

    accum = {a: first_dist.get(a, 0.0) / k_runs for a in rec.action_space}
    top_actions: list[str] = [first_top_act]

    for _run_idx in range(1, k_runs):
        perm = list(evidence)
        rng.shuffle(perm)
        dist = engine.predict_action_dist(
            rec.prompt,
            rec.action_space,
            context_evidence=perm,
            use_adapter=False,
        )
        for a, p in dist.items():
            accum[a] += p / k_runs
        top_actions.append(max(dist.items(), key=lambda kv: kv[1])[0])

    majority = max(set(top_actions), key=top_actions.count)
    consistency = top_actions.count(majority) / float(k_runs)
    return accum, consistency


def _classify_distribution(
    q_dist: dict[str, float],
    old_action: str,
    consistency: float,
    tau_sup: float,
    tau_low: float,
    gamma_min: float = 0.66,
    *,
    allow_fallback_revert: bool = True,
) -> tuple[BranchDecision, str, dict[str, float]]:
    """Three-way branch classification with explicit uncertain band."""
    action_space = list(q_dist.keys())
    non_exec = {ACTION_CLARIFY, ACTION_SKIP}
    p_old = q_dist.get(old_action, 0.0)

    if p_old >= tau_sup and consistency >= gamma_min:
        return BranchDecision.KEEP, old_action, q_dist

    # Check if an alternative executable fallback action is strongly supported by S_-A
    if allow_fallback_revert:
        alt_exec = [(a, p) for a, p in q_dist.items() if a != old_action and a not in non_exec]
        if alt_exec:
            best_alt, best_alt_p = max(alt_exec, key=lambda kv: kv[1])
            if p_old < tau_low and best_alt_p >= tau_sup and consistency >= gamma_min:
                return BranchDecision.REVERT, best_alt, _make_sharp_dist(best_alt, action_space, conf=0.98)
        max_exec_p = max([p for a, p in q_dist.items() if a not in non_exec], default=0.0)
    else:
        max_exec_p = p_old

    if max_exec_p < tau_low and consistency >= gamma_min:
        stop_act = ACTION_CLARIFY if ACTION_CLARIFY in action_space else action_space[-1]
        return BranchDecision.NARROW, stop_act, _make_sharp_dist(stop_act, action_space, conf=0.98)

    return BranchDecision.UNCERTAIN, old_action, q_dist


def _resolve_single_record_teacher(
    engine: BaseLoRAEngine,
    retriever: HybridEvidenceRetriever,
    rec: ConsolidationRecord,
    config: Phase2Config,
    risk_policy: str,
    rng: random.Random,
) -> tuple[BranchDecision, str, dict[str, float], float, bool, list[str]]:
    """Run recall-first retrieval + self-consistent counterfactual teacher on one record."""
    evid = retriever.retrieve(
        query_text=rec.prompt,
        tool_schema=rec.tool_schema,
        rule_cluster_id=rec.rule_cluster_id,
        premise_slots=rec.premise_slots,
        top_k=config.top_k_initial,
    )
    q_dist, consistency = _query_self_consistent_teacher(
        engine,
        rec,
        evid,
        config.num_permutations,
        rng,
        fast_accept_conf=config.fast_accept_conf,
    )
    has_fb = any(e.kind in {"fallback_clause", "fallback_rule"} for e in evid)
    decision, chosen_act, cf_dist = _classify_distribution(
        q_dist,
        rec.target_action,
        consistency,
        config.tau_sup,
        config.tau_low,
        config.gamma_min,
        allow_fallback_revert=has_fb,
    )
    used_expanded = False

    # Uncertain band firewall: expand retrieval recall before committing any erase decision
    if decision == BranchDecision.UNCERTAIN:
        used_expanded = True
        evid = retriever.retrieve(
            query_text=rec.prompt,
            tool_schema=rec.tool_schema,
            rule_cluster_id=rec.rule_cluster_id,
            premise_slots=rec.premise_slots,
            top_k=config.top_k_expanded,
        )
        q_dist2, consistency2 = _query_self_consistent_teacher(
            engine,
            rec,
            evid,
            config.num_permutations,
            rng,
            fast_accept_conf=config.fast_accept_conf,
        )
        has_fb2 = any(e.kind in {"fallback_clause", "fallback_rule"} for e in evid)
        decision, chosen_act, cf_dist = _classify_distribution(
            q_dist2,
            rec.target_action,
            consistency2,
            config.tau_sup,
            config.tau_low,
            config.gamma_min,
            allow_fallback_revert=has_fb2,
        )
        consistency = consistency2

        # Still uncertain after expanded recall -> risk-based policy fallback
        if decision == BranchDecision.UNCERTAIN:
            if risk_policy == "conservative":
                stop_act = ACTION_CLARIFY if ACTION_CLARIFY in rec.action_space else rec.action_space[-1]
                decision = BranchDecision.NARROW
                chosen_act = stop_act
                cf_dist = _make_sharp_dist(stop_act, rec.action_space, conf=0.90)
            else:
                decision = BranchDecision.KEEP
                chosen_act = rec.target_action
                cf_dist = q_dist2

    evid_ids = [e.exp_id for e in evid]
    return decision, chosen_act, cf_dist, consistency, used_expanded, evid_ids


def _resolve_equiv_class_consensus(
    engine: BaseLoRAEngine,
    retriever: HybridEvidenceRetriever,
    class_recs: list[ConsolidationRecord],
    fallback_rec: ConsolidationRecord,
    config: Phase2Config,
    risk_policy: str,
    rng: random.Random,
    *,
    has_structured_rules: bool,
) -> tuple[BranchDecision, str, dict[str, float], float, bool, list[str]]:
    """Resolve an equivalence class via single-rep (structured/single-entity) or K-rep majority vote.

    For unstructured natural-language policy families containing multiple distinct instances
    (e.g., heterogeneous customer tickets sharing one policy rule in tau2-bench), selecting up to
    `equiv_consensus_k` shortest distinct-entity tickets and taking a majority vote eliminates
    single-ticket multi-intent noise and intra-family label contradictions while cutting teacher calls.
    """
    best_by_entity: dict[str, ConsolidationRecord] = {}
    for cand in class_recs:
        prev = best_by_entity.get(cand.entity)
        if prev is None or len(cand.prompt) < len(prev.prompt):
            best_by_entity[cand.entity] = cand
    distinct_recs = sorted(best_by_entity.values(), key=lambda r: (len(r.prompt), r.record_id))

    use_consensus = (
        (not has_structured_rules)
        and len(distinct_recs) >= 2
        and int(config.equiv_consensus_k) > 1
    )
    if not use_consensus:
        return _resolve_single_record_teacher(
            engine, retriever, fallback_rec, config, risk_policy, rng
        )

    reps = distinct_recs[: int(config.equiv_consensus_k)]
    votes: list[tuple[BranchDecision, str, dict[str, float], float, bool, list[str]]] = [
        _resolve_single_record_teacher(engine, retriever, rep, config, risk_policy, rng)
        for rep in reps
    ]

    # Majority vote over (decision, chosen_action); tie-break by mean teacher confidence on chosen_action
    by_key: dict[tuple[BranchDecision, str], list[tuple[dict[str, float], float, bool, list[str]]]] = {}
    for dec, act, dist, cons, used_exp, eids in votes:
        by_key.setdefault((dec, act), []).append((dist, cons, used_exp, eids))

    def _score_bucket(
        item: tuple[tuple[BranchDecision, str], list[tuple[dict[str, float], float, bool, list[str]]]]
    ) -> tuple[int, float]:
        (_dec, act), entries = item
        mean_conf = sum(float(d.get(act, 0.0)) for d, _c, _e, _ids in entries) / max(1, len(entries))
        return (len(entries), mean_conf)

    (win_dec, win_act), win_entries = max(by_key.items(), key=_score_bucket)
    # Pick highest-confidence distribution among winning votes as canonical prototype
    best_dist, _best_c, _best_exp, _best_ids = max(
        win_entries, key=lambda entry: float(entry[0].get(win_act, 0.0))
    )
    consensus_consistency = float(len(win_entries)) / float(max(1, len(reps)))
    used_expanded = any(e for _d, _c, e, _ids in win_entries)
    merged_eids: list[str] = []
    seen_eids: set[str] = set()
    for _d, _c, _e, eids in win_entries:
        for eid in eids:
            if eid not in seen_eids:
                seen_eids.add(eid)
                merged_eids.append(eid)
    return win_dec, win_act, dict(best_dist), consensus_consistency, used_expanded, merged_eids


def run_phase2_counterfactual(
    engine: BaseLoRAEngine,
    phase1: Phase1Output,
    config: Phase2Config,
    *,
    oracle_resolver: Callable[[dict[str, str], str, set[str], bool], str] | None = None,
) -> Phase2Output:
    """Resolve conjunctive vs disjunctive support for every A-touching candidate branch."""
    rng = random.Random(config.seed)
    retriever = HybridEvidenceRetriever(phase1.remaining_experiences)
    remaining_source_ids = set(phase1.remaining_experiences.keys())

    keep_res: list[CounterfactualResolution] = []
    narrow_res: list[CounterfactualResolution] = []
    revert_res: list[CounterfactualResolution] = []
    all_res: list[CounterfactualResolution] = []

    # 1. Handle Mode-P forced policy revocations immediately (bypass epistemic redundancy)
    forced_expanded = _expand_premise_probes(phase1.forced_policy_revocations, config.include_premise_probes)
    forced_pre_dists = (
        engine.predict_action_dist_batch([(r.prompt, r.action_space) for r in forced_expanded], use_adapter=True)
        if forced_expanded
        else []
    )
    for rec, pre_dist in zip(forced_expanded, forced_pre_dists):
        stop_act = ACTION_CLARIFY if ACTION_CLARIFY in rec.action_space else rec.action_space[-1]
        cf_dist = _make_sharp_dist(stop_act, rec.action_space, conf=0.97)
        delta_cf = pre_dist.get(rec.target_action, 0.0) - cf_dist.get(rec.target_action, 0.0)
        res = CounterfactualResolution(
            record=rec,
            decision=BranchDecision.NARROW,
            pre_action_dist=pre_dist,
            cf_target_dist=cf_dist,
            target_action=stop_act,
            self_consistency=1.0,
            delta_cf=delta_cf,
            used_expanded_recall=False,
            retrieved_exp_ids=[],
        )
        narrow_res.append(res)
        all_res.append(res)

    # 2. Handle Mode-E epistemic candidates via frozen 7B counterfactual teacher (or Oracle upper bound)
    #    with provenance equivalence-class deduplication and K-representative majority-vote consensus.
    epistemic_expanded = _expand_premise_probes(phase1.epistemic_candidates, config.include_premise_probes)
    grouped_by_equiv: dict[tuple, list[ConsolidationRecord]] = {}
    if config.use_equiv_class_dedup:
        for rec in epistemic_expanded:
            grouped_by_equiv.setdefault(_branch_equiv_key(rec), []).append(rec)
    has_structured_rules = any(
        e.kind in {"rule", "premise_rule"}
        for exps in phase1.remaining_experiences.values()
        for e in exps
    )
    equiv_cache: dict[tuple, tuple[BranchDecision, str, dict[str, float], float, bool, list[str]]] = {}
    epistemic_pre_dists = (
        engine.predict_action_dist_batch([(r.prompt, r.action_space) for r in epistemic_expanded], use_adapter=True)
        if epistemic_expanded
        else []
    )
    for rec, pre_dist in zip(epistemic_expanded, epistemic_pre_dists):

        if config.use_oracle_resolver and oracle_resolver is not None:
            gold_act = oracle_resolver(
                rec.premise_slots,
                rec.rule_cluster_id,
                remaining_source_ids,
                rec.is_premise_probe,
            )
            cf_dist = _make_sharp_dist(gold_act, rec.action_space, conf=0.96)
            if gold_act == rec.target_action:
                decision = BranchDecision.KEEP
            elif gold_act in {ACTION_CLARIFY, ACTION_SKIP}:
                decision = BranchDecision.NARROW
            else:
                decision = BranchDecision.REVERT
            consistency = 1.0
            used_expanded = False
            evid_ids = ["ORACLE"]
            chosen_act = gold_act
        else:
            eq_key = _branch_equiv_key(rec) if config.use_equiv_class_dedup else None
            if eq_key is not None:
                if eq_key not in equiv_cache:
                    equiv_cache[eq_key] = _resolve_equiv_class_consensus(
                        engine,
                        retriever,
                        grouped_by_equiv.get(eq_key, [rec]),
                        rec,
                        config,
                        phase1.request.risk_policy,
                        rng,
                        has_structured_rules=has_structured_rules,
                    )
                decision, cached_act, cached_dist, consistency, used_expanded, evid_ids = equiv_cache[eq_key]
                chosen_act, cf_dist = _project_cf_dist_to_space(decision, cached_act, cached_dist, rec.action_space)
            else:
                decision, chosen_act, cf_dist, consistency, used_expanded, evid_ids = (
                    _resolve_single_record_teacher(
                        engine, retriever, rec, config, phase1.request.risk_policy, rng
                    )
                )

        delta_cf = pre_dist.get(rec.target_action, 0.0) - cf_dist.get(rec.target_action, 0.0)
        res = CounterfactualResolution(
            record=rec,
            decision=decision,
            pre_action_dist=pre_dist,
            cf_target_dist=cf_dist,
            target_action=chosen_act,
            self_consistency=consistency,
            delta_cf=delta_cf,
            used_expanded_recall=used_expanded,
            retrieved_exp_ids=evid_ids,
        )
        all_res.append(res)
        if decision == BranchDecision.KEEP:
            keep_res.append(res)
        elif decision == BranchDecision.REVERT:
            revert_res.append(res)
        else:
            narrow_res.append(res)

    skipped_update = (len(narrow_res) + len(revert_res)) == 0
    return Phase2Output(
        keep_resolutions=keep_res,
        narrow_resolutions=narrow_res,
        revert_resolutions=revert_res,
        all_resolutions=all_res,
        skipped_update=skipped_update,
        retriever=retriever,
    )

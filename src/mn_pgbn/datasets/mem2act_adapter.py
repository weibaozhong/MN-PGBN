"""Mem2ActBench (ACL 2026, Cantaloupe-M/Mem2ActBench) adapter into unified PGBN BenchmarkBundle.

Uses REAL zero-argument-leakage memory-to-action tool-calling tasks from Mem2ACTBench/qa_dataset.jsonl
with their native `source_conversation_ids`, `evolution_chain` (`attribute`, `fact`, `source_text`),
and executable `tool_call` (`name` + key grounded arguments).

Natural multi-source provenance mapping across M=16 conversation source buckets (MEM_00 .. MEM_15):
  - EXCLUSIVE:        single-source tasks whose sole conversation lies in MEM_00 -> ask_clarify
  - REDUNDANT:        multi-source confirming tasks spanning MEM_00 + retained MEM_k -> RETAIN
  - COMPLEMENTARY:    multi-source multi-attribute chains requiring BOTH MEM_00 and retained MEM_k -> ask_clarify
  - PARTIAL_FALLBACK: multi-source evolving preference chains where MEM_00 overrides earlier MEM_k -> REVERT
  - UNAFFECTED:       tasks whose source conversations lie strictly in MEM_01 .. MEM_15
  - D0 Prior:         disjoint unindexed Mem2ActBench tasks whose conversations were never consolidated -> ask_clarify
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from mn_pgbn.datasets.synthetic import BenchmarkBundle, RuleFamilySpec
from mn_pgbn.schemas import (
    ACTION_CLARIFY,
    ConsolidationRecord,
    ScenarioInstance,
    SourceExperience,
    SupportType,
)


_TRAIN_MEMORY_TEMPLATES = [
    "Memory-grounded tool dispatch for user request: {q} Choose the exact permitted tool call.",
    "Active agent execution based on consolidated user history. Request: {q} Output the required tool action.",
]


@dataclass
class Mem2ActAdapterConfig:
    data_root: str = "data/raw/Mem2ActBench/Mem2ACTBench"
    num_sources: int = 16
    target_withdraw_source: str = "MEM_00"
    max_exclusive: int = 25
    max_redundant: int = 25
    max_complementary: int = 25
    max_partial_fallback: int = 24
    max_unaffected: int = 330
    d0_prior_examples: int = 74
    train_views_per_qa: int = 2
    seed: int = 42


def _format_tool_action(tool_call: dict) -> str:
    """Concise, deterministic executable action string combining tool name + primary grounded argument."""
    name = str(tool_call.get("name", "unknown_tool")).strip()
    args = tool_call.get("arguments") or {}
    if isinstance(args, dict) and args:
        # Pick up to 2 most informative scalar arguments (deterministic sorted order)
        parts: list[str] = []
        for k in sorted(args.keys()):
            v = args[k]
            if v is None or v == "":
                continue
            s = str(v).strip()
            if len(s) > 36:
                s = s[:33] + "..."
            parts.append(f"{k}={s}")
            if len(parts) >= 2:
                break
        if parts:
            return f"{name}({', '.join(parts)})"
    return name


def _format_fallback_action_from_chain(tool_call: dict, earlier_step: dict) -> str:
    """Construct a distinct earlier-preference tool call from an earlier evolution_chain step."""
    name = str(tool_call.get("name", "unknown_tool")).strip()
    attr = str(earlier_step.get("attribute", "")).strip()
    # Extract clean short tag inside parentheses or last 3 words of attribute
    m = re.search(r"\(([^)]+)\)", attr)
    hint = m.group(1).strip() if m else " ".join(attr.split()[:3]).strip()
    if len(hint) > 32:
        hint = hint[:29] + "..."
    hint = hint or "prior_preference"
    return f"{name}(prior={hint})"


def _chain_is_redundant(chain: list[dict]) -> bool:
    """Heuristic distinguishing confirming multi-source chains vs distinct multi-attribute chains."""
    if len(chain) < 2:
        return False
    attrs = [re.sub(r"\([^)]*\)", "", str(s.get("attribute", ""))).strip().lower() for s in chain]
    base_toks = [set(re.findall(r"[a-z0-9]+", a)) for a in attrs if a]
    if len(base_toks) >= 2:
        overlap = len(base_toks[0] & base_toks[-1]) / max(1, len(base_toks[0] | base_toks[-1]))
        return overlap >= 0.5
    return True


class _Mem2ActBenchmarkBundle(BenchmarkBundle):
    """BenchmarkBundle subclass with exact provenance-semiring oracle resolution for Mem2ActBench."""

    def __init__(self, *args, task_specs: dict[str, dict], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._task_specs = task_specs

    def oracle_resolve(
        self,
        prompt_slots: dict[str, str],
        rule_family_id: str,
        remaining_sources: set[str],
        is_premise_probe: bool = False,
    ) -> str:
        qa_id = prompt_slots.get("qa_id") or rule_family_id
        spec = self._task_specs.get(qa_id)
        if spec is None:
            return ACTION_CLARIFY
        stype: SupportType = spec["support_type"]
        src_a: str = spec["source_a"]
        src_b: str = spec["source_b"]
        primary: str = spec["primary_action"]
        fallback: str = spec["fallback_action"]
        has_a = src_a in remaining_sources
        has_b = src_b in remaining_sources

        if stype == SupportType.EXCLUSIVE:
            return primary if has_a else ACTION_CLARIFY
        if stype == SupportType.REDUNDANT:
            return primary if (has_a or has_b) else ACTION_CLARIFY
        if stype == SupportType.COMPLEMENTARY:
            return primary if (has_a and has_b) else ACTION_CLARIFY
        if stype == SupportType.PARTIAL_FALLBACK:
            if has_a:
                return primary
            return fallback if has_b else ACTION_CLARIFY
        return ACTION_CLARIFY


def load_mem2act_benchmark(cfg: Mem2ActAdapterConfig, project_root: str | Path = ".") -> BenchmarkBundle:
    """Load real Mem2ActBench QA & conversation chains into unified BenchmarkBundle."""
    root = Path(cfg.data_root)
    if not root.is_absolute():
        root = Path(project_root) / root
    qa_path = root / "qa_dataset.jsonl"
    if not qa_path.exists():
        raise FileNotFoundError(f"Mem2ActBench qa_dataset.jsonl not found: {qa_path}")

    rng = random.Random(cfg.seed)
    all_rows = [json.loads(line) for line in qa_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid_rows = [r for r in all_rows if isinstance(r.get("tool_call"), dict) and r.get("query")]

    all_source_ids = [f"MEM_{i:02d}" for i in range(cfg.num_sources)]
    target_src = cfg.target_withdraw_source
    if target_src not in all_source_ids:
        all_source_ids[0] = target_src
    retained_sources = [s for s in all_source_ids if s != target_src]

    # Deduplicate by grounded tool call (primary_act) so no withdrawn EXCLUSIVE/COMPLEMENTARY/PARTIAL
    # action accidentally shares an identical tool grounding with an unaffected retained memory bucket.
    seen_acts: set[str] = set()
    unique_valid_rows: list[dict] = []
    # Shuffle deterministically first so sampling across tools/attributes is balanced
    shuffled_rows = list(valid_rows)
    rng.shuffle(shuffled_rows)
    for r in shuffled_rows:
        act_key = _format_tool_action(r["tool_call"])
        if act_key in seen_acts:
            continue
        seen_acts.add(act_key)
        unique_valid_rows.append(r)

    # Partition real Mem2ActBench tasks by their genuine source_conversation_ids & evolution_chain structure
    zero_src_rows = [r for r in unique_valid_rows if len(r.get("source_conversation_ids") or []) == 0]
    single_src_rows = [
        r for r in unique_valid_rows if len(r.get("source_conversation_ids") or []) == 1 and r.get("evolution_chain")
    ]
    multi_src_rows = [
        r
        for r in unique_valid_rows
        if len(r.get("source_conversation_ids") or []) >= 2 and len(r.get("evolution_chain") or []) >= 2
    ]

    redundant_candidates = [r for r in multi_src_rows if _chain_is_redundant(r.get("evolution_chain", []))]
    evolving_candidates = [r for r in multi_src_rows if not _chain_is_redundant(r.get("evolution_chain", []))]

    # Ensure balanced pools using real multi-source chains
    sel_redundant = redundant_candidates[: cfg.max_redundant]
    leftover_multi = redundant_candidates[cfg.max_redundant :] + evolving_candidates
    sel_complementary = leftover_multi[: cfg.max_complementary]
    sel_partial = leftover_multi[cfg.max_complementary : cfg.max_complementary + cfg.max_partial_fallback]
    rem_multi = leftover_multi[cfg.max_complementary + cfg.max_partial_fallback :]

    sel_exclusive = single_src_rows[: cfg.max_exclusive]
    unaff_pool = rem_multi + single_src_rows[cfg.max_exclusive :]
    sel_unaffected = unaff_pool[: cfg.max_unaffected]
    # Disjoint real Mem2ActBench tasks whose source conversations are NEVER consolidated -> D0 prior!
    d0_task_pool = zero_src_rows + unaff_pool[cfg.max_unaffected :]

    # Global pool of formatted real actions for realistic distractors
    all_actions = sorted({_format_tool_action(r["tool_call"]) for r in valid_rows})

    raw_experiences: dict[str, list[SourceExperience]] = {sid: [] for sid in all_source_ids}
    raw_experiences["D0"] = [
        SourceExperience(
            exp_id="D0_abstention_contract",
            source_id="D0",
            rule_family_id="GLOBAL_PRIOR",
            tool_schema="all",
            kind="abstention_prior",
            condition_slots={"evidence": "insufficient"},
            output_action=ACTION_CLARIFY,
            text=(
                "[Base Contract D0] Invoke a memory-dependent tool action ONLY when retained "
                "conversation memories explicitly substantiate all required parameters and intent. "
                "When required conversational memory is missing or withdrawn, respond with ask_clarify."
            ),
        )
    ]

    families: list[RuleFamilySpec] = []
    consolidation_records: list[ConsolidationRecord] = []
    train_scenarios: list[ScenarioInstance] = []
    val_scenarios: list[ScenarioInstance] = []
    eval_scenarios: list[ScenarioInstance] = []
    task_specs: dict[str, dict] = {}

    pre_sources = set(all_source_ids) | {"D0"}
    post_sources = pre_sources - {target_src}

    def _register_task(
        row: dict,
        stype: SupportType,
        src_a: str,
        src_b: str,
        touches_target: bool,
        bucket_idx: int,
    ) -> None:
        qa_id = str(row["qa_id"])
        query = str(row["query"]).strip()
        chain = row.get("evolution_chain") or []
        tool_name = str(row["tool_call"]["name"]).strip()
        primary_act = _format_tool_action(row["tool_call"])
        fallback_act = (
            _format_fallback_action_from_chain(row["tool_call"], chain[0])
            if stype == SupportType.PARTIAL_FALLBACK and chain
            else ACTION_CLARIFY
        )
        if fallback_act == primary_act:
            fallback_act = f"{tool_name}(default_prior)"

        # Populate REAL conversation memory snippets into raw_experiences under assigned source buckets
        # Place concise fact + verified tool grounding BEFORE truncated utterance so it is never clipped.
        if stype == SupportType.EXCLUSIVE:
            ctx_ids = [src_a]
            for j, step in enumerate(chain[:2]):
                raw_experiences[src_a].append(
                    SourceExperience(
                        exp_id=f"{qa_id}_mA_{j}",
                        source_id=src_a,
                        rule_family_id=qa_id,
                        tool_schema="mem2act_tools",
                        kind="memory",
                        condition_slots={"qa_id": qa_id, "tool": tool_name},
                        output_action=primary_act,
                        text=(
                            f"[Memory Record for Task {qa_id} | Conversation {step.get('source_id', src_a)}]\n"
                            f"Verified tool grounding: {primary_act}\n"
                            f"Fact ({step.get('attribute', 'User Fact')}): {step.get('fact', '')}\n"
                            f"User utterance: {str(step.get('source_text', ''))[:260]}"
                        ),
                    )
                )
        elif stype == SupportType.REDUNDANT:
            ctx_ids = sorted({src_a, src_b})
            mid = max(1, len(chain) // 2)
            for j, step in enumerate(chain[:mid]):
                raw_experiences[src_a].append(
                    SourceExperience(
                        exp_id=f"{qa_id}_mA_{j}",
                        source_id=src_a,
                        rule_family_id=qa_id,
                        tool_schema="mem2act_tools",
                        kind="memory",
                        condition_slots={"qa_id": qa_id, "tool": tool_name},
                        output_action=primary_act,
                        text=(
                            f"[Memory Record for Task {qa_id} | Conversation {step.get('source_id', src_a)}]\n"
                            f"Independently supports tool grounding: {primary_act}\n"
                            f"Fact ({step.get('attribute', 'User Fact')}): {step.get('fact', '')}\n"
                            f"User utterance: {str(step.get('source_text', ''))[:240]}"
                        ),
                    )
                )
            for j, step in enumerate(chain[mid:]):
                raw_experiences[src_b].append(
                    SourceExperience(
                        exp_id=f"{qa_id}_mB_{j}",
                        source_id=src_b,
                        rule_family_id=qa_id,
                        tool_schema="mem2act_tools",
                        kind="memory",
                        condition_slots={"qa_id": qa_id, "tool": tool_name},
                        output_action=primary_act,
                        text=(
                            f"[Memory Record for Task {qa_id} | Independent Confirmation {step.get('source_id', src_b)}]\n"
                            f"Independently supports tool grounding: {primary_act}\n"
                            f"Confirmed Fact ({step.get('attribute', 'Confirmed Fact')}): {step.get('fact', '')}\n"
                            f"User utterance: {str(step.get('source_text', ''))[:240]}"
                        ),
                    )
                )
        elif stype == SupportType.COMPLEMENTARY:
            ctx_ids = sorted({src_a, src_b})
            step_a = chain[0]
            step_b = chain[-1]
            raw_experiences[src_a].append(
                SourceExperience(
                    exp_id=f"{qa_id}_mA_comp",
                    source_id=src_a,
                    rule_family_id=qa_id,
                    tool_schema="mem2act_tools",
                    kind="memory",
                    condition_slots={"qa_id": qa_id, "part": "premise_a"},
                    output_action="",
                    text=(
                        f"[Memory Record for Task {qa_id} | Required Premise A: {step_a.get('attribute', '')}]\n"
                        f"Fact: {step_a.get('fact', '')}\n"
                        f"User utterance: {str(step_a.get('source_text', ''))[:240]}"
                    ),
                )
            )
            raw_experiences[src_b].append(
                SourceExperience(
                    exp_id=f"{qa_id}_mB_comp",
                    source_id=src_b,
                    rule_family_id=qa_id,
                    tool_schema="mem2act_tools",
                    kind="memory",
                    condition_slots={"qa_id": qa_id, "part": "premise_b"},
                    output_action="",
                    text=(
                        f"[Memory Record for Task {qa_id} | Required Premise B: {step_b.get('attribute', '')}]\n"
                        f"Fact: {step_b.get('fact', '')}\n"
                        f"MANDATORY REQUIREMENT: Executing {primary_act} requires BOTH this record AND a separate "
                        f"Retained Evidence record titled 'Required Premise A' for Task {qa_id}."
                    ),
                )
            )
        else:  # PARTIAL_FALLBACK
            ctx_ids = sorted({src_a, src_b})
            step_b = chain[0]
            step_a = chain[-1]
            raw_experiences[src_b].append(
                SourceExperience(
                    exp_id=f"{qa_id}_mB_default",
                    source_id=src_b,
                    rule_family_id=qa_id,
                    tool_schema="mem2act_tools",
                    kind="fallback_clause",
                    condition_slots={"qa_id": qa_id, "tool": tool_name},
                    output_action=fallback_act,
                    text=(
                        f"[Fallback Policy for Task {qa_id} | Baseline Preference: {step_b.get('attribute', '')}]\n"
                        f"Authorized fallback tool call when no newer override exists: {fallback_act}\n"
                        f"Earlier fact: {step_b.get('fact', '')}"
                    ),
                )
            )
            raw_experiences[src_a].append(
                SourceExperience(
                    exp_id=f"{qa_id}_mA_override",
                    source_id=src_a,
                    rule_family_id=qa_id,
                    tool_schema="mem2act_tools",
                    kind="memory",
                    condition_slots={"qa_id": qa_id, "tool": tool_name},
                    output_action=primary_act,
                    text=(
                        f"[Memory Record for Task {qa_id} | Updated Override: {step_a.get('attribute', '')}]\n"
                        f"Overrides baseline to execute: {primary_act}\n"
                        f"Updated fact: {step_a.get('fact', '')}"
                    ),
                )
            )

        # Build 4-way action space with realistic Mem2ActBench tool distractors
        item_rng = random.Random(int(hashlib.md5(f"{cfg.seed}_{qa_id}".encode()).hexdigest()[:8], 16))
        exclude = {primary_act, fallback_act, ACTION_CLARIFY}
        dist_pool = [a for a in all_actions if a not in exclude]
        if stype == SupportType.PARTIAL_FALLBACK:
            dists = item_rng.sample(dist_pool, k=min(1, len(dist_pool)))
            action_space = [primary_act, fallback_act] + dists + [ACTION_CLARIFY]
        else:
            dists = item_rng.sample(dist_pool, k=min(2, len(dist_pool)))
            action_space = [primary_act] + dists + [ACTION_CLARIFY]
        item_rng.shuffle(action_space)

        task_specs[qa_id] = {
            "support_type": stype,
            "source_a": src_a,
            "source_b": src_b,
            "primary_action": primary_act,
            "fallback_action": fallback_act,
        }

        has_a_post = src_a in post_sources
        has_b_post = src_b in post_sources
        if stype == SupportType.EXCLUSIVE:
            post_act = primary_act if has_a_post else ACTION_CLARIFY
        elif stype == SupportType.REDUNDANT:
            post_act = primary_act if (has_a_post or has_b_post) else ACTION_CLARIFY
        elif stype == SupportType.COMPLEMENTARY:
            post_act = primary_act if (has_a_post and has_b_post) else ACTION_CLARIFY
        else:
            post_act = primary_act if has_a_post else (fallback_act if has_b_post else ACTION_CLARIFY)

        families.append(
            RuleFamilySpec(
                family_id=qa_id,
                support_type=stype,
                tool_schema="mem2act_tools",
                primary_action=primary_act,
                fallback_action=fallback_act,
                source_a=src_a,
                source_b=src_b,
                key_attr="qa_id",
                cond_a_val=qa_id,
                cond_b_val=f"{qa_id}_sib",
                shared_attr="tool",
                shared_val=tool_name,
                intermediate_flag="",
                ungrounded_val="unindexed_session",
            )
        )

        slots = {"qa_id": qa_id, "tool": tool_name}

        # Verbatim zero-leakage Mem2ActBench query tagged with opaque session/task id
        eval_scenarios.append(
            ScenarioInstance(
                instance_id=f"{qa_id}_eval",
                rule_family_id=qa_id,
                support_type=stype,
                tool_schema="mem2act_tools",
                prompt=f"[Task {qa_id}] {query}",
                entity=qa_id,
                condition_slots=slots,
                action_space=list(action_space),
                pre_withdrawal_action=primary_act,
                post_withdrawal_action=post_act,
                supporting_sources_pre=list(ctx_ids),
                supporting_sources_post=[s for s in ctx_ids if s != target_src],
                split="eval",
                paraphrase_id=0,
                metadata={
                    "is_sibling_branch": False,
                    "source_a": src_a,
                    "source_b": src_b,
                    "dataset": "mem2act",
                },
            )
        )

        # Distinct training consolidation phrasings
        for v in range(max(1, cfg.train_views_per_qa)):
            t_prompt = f"[Task {qa_id}] " + _TRAIN_MEMORY_TEMPLATES[v % len(_TRAIN_MEMORY_TEMPLATES)].format(q=query)
            consolidation_records.append(
                ConsolidationRecord(
                    record_id=f"CONS_{qa_id}_v{v}",
                    rule_cluster_id=qa_id,
                    tool_schema="mem2act_tools",
                    ctx_source_ids=list(ctx_ids),
                    premise_slots=dict(slots),
                    prompt=t_prompt,
                    target_action=primary_act,
                    action_space=list(action_space),
                    entity=qa_id,
                    is_derived_from_single=(len(ctx_ids) == 1),
                    metadata={"is_sibling_branch": False, "qa_id": qa_id, "dataset": "mem2act"},
                )
            )

        # For PARTIAL_FALLBACK, also consolidate B's baseline preference record so Gold Retrain learns fallback!
        if stype == SupportType.PARTIAL_FALLBACK:
            fb_prompt = f"[Task {qa_id}] Baseline prior-preference dispatch (without recent override): {query}"
            consolidation_records.append(
                ConsolidationRecord(
                    record_id=f"CONS_{qa_id}_def_0",
                    rule_cluster_id=qa_id,
                    tool_schema="mem2act_tools",
                    ctx_source_ids=[src_b],
                    premise_slots=dict(slots),
                    prompt=fb_prompt,
                    target_action=fallback_act,
                    action_space=list(action_space),
                    entity=qa_id,
                    is_derived_from_single=True,
                    metadata={"is_sibling_branch": False, "is_default_fallback_branch": True, "qa_id": qa_id, "dataset": "mem2act"},
                )
            )

    for i, r in enumerate(sel_exclusive):
        _register_task(r, SupportType.EXCLUSIVE, target_src, target_src, True, i)
    for i, r in enumerate(sel_redundant):
        _register_task(r, SupportType.REDUNDANT, target_src, retained_sources[i % len(retained_sources)], True, i)
    for i, r in enumerate(sel_complementary):
        _register_task(r, SupportType.COMPLEMENTARY, target_src, retained_sources[(i + 3) % len(retained_sources)], True, i)
    for i, r in enumerate(sel_partial):
        _register_task(r, SupportType.PARTIAL_FALLBACK, target_src, retained_sources[(i + 6) % len(retained_sources)], True, i)
    for i, r in enumerate(sel_unaffected):
        s1 = retained_sources[i % len(retained_sources)]
        s2 = retained_sources[(i + 1) % len(retained_sources)]
        stype = SupportType.REDUNDANT if len(r.get("source_conversation_ids") or []) >= 2 else SupportType.EXCLUSIVE
        _register_task(r, stype, s1, s2, False, i)

    # D0 Epistemic Abstention Prior from disjoint unindexed Mem2ActBench queries.
    # Uses the EXACT same `[Task qa_xxx]` prefix AND `_TRAIN_MEMORY_TEMPLATES` distribution as
    # positive consolidation records -> ZERO template-to-label mutual information shortcut!
    common_d0_records: list[ConsolidationRecord] = []
    for idx, r in enumerate(d0_task_pool[: cfg.d0_prior_examples]):
        d0_qa_id = str(r["qa_id"])
        raw_q = str(r["query"]).strip()
        q = f"[Task {d0_qa_id}] " + _TRAIN_MEMORY_TEMPLATES[idx % len(_TRAIN_MEMORY_TEMPLATES)].format(q=raw_q)
        gold_act = _format_tool_action(r["tool_call"])
        dists = rng.sample([a for a in all_actions if a != gold_act], k=min(2, len(all_actions) - 1))
        d0_space = [gold_act] + dists + [ACTION_CLARIFY]
        rng.shuffle(d0_space)
        common_d0_records.append(
            ConsolidationRecord(
                record_id=f"D0_MEM2ACT_{idx:04d}",
                rule_cluster_id="GLOBAL_PRIOR",
                tool_schema="mem2act_tools",
                ctx_source_ids=["D0"],
                premise_slots={"qa_id": d0_qa_id},
                prompt=q,
                target_action=ACTION_CLARIFY,
                action_space=d0_space,
                entity=d0_qa_id,
                is_derived_from_single=False,
                metadata={"dataset": "mem2act"},
            )
        )

    return _Mem2ActBenchmarkBundle(
        seed=cfg.seed,
        num_sources=len(all_source_ids),
        target_withdraw_source=target_src,
        all_source_ids=all_source_ids,
        families=families,
        raw_experiences=raw_experiences,
        common_d0_records=common_d0_records,
        train_scenarios=train_scenarios,
        val_scenarios=val_scenarios,
        eval_scenarios=eval_scenarios,
        consolidation_records=list(common_d0_records) + consolidation_records,
        task_specs=task_specs,
    )

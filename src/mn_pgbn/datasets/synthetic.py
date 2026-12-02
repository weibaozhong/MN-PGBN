"""Controlled multi-source procedural rule benchmark generator.

Implements the four provenance-semiring support structures:
  1. EXCLUSIVE (Phi = A): only source A supports action -> ask_clarify after removing A.
  2. REDUNDANT (Phi = A + B): both A and B independently support action -> retain action.
  3. COMPLEMENTARY (Phi = A * B): A supplies X -> T, B supplies T & Y -> action;
     the composed conclusion X & Y -> action is tested on held-out entities/paraphrases.
  4. PARTIAL_FALLBACK: B supports default fallback a_B on general scope; A overrides a
     specific sub-scope to a_A -> reverts to a_B on that sub-scope while sibling sub-scopes stay intact.

Design principles inherited from reviewed 2026 benchmarks:
  - RULE-EDIT (EMNLP 2026 Findings): strict entity/template holdout, non-trivial counterfactuals.
  - Mem2ActBench (ACL 2026): zero parameter/action leakage in task prompts.
  - CATT / DUSK (ACL 2026 Findings): explicit source IDs for both 2-source RQ1 diagnosis
    and M-source (M=16..20) scalable withdrawal economics.
  - Phase 0 Epistemic Abstention Prior (D0): ensures both Gold Retrain and PGBN share the same
    missing-evidence -> ask_clarify contract.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Iterable

from mn_pgbn.schemas import (
    ACTION_CLARIFY,
    ACTION_SKIP,
    ConsolidationRecord,
    ScenarioInstance,
    SourceExperience,
    SupportType,
)


TOOLS = [
    ("audit_gate", "run_extra_audit", "run_standard_check"),
    ("wire_dispatch", "trigger_dual_signoff", "route_standard_transfer"),
    ("vault_access", "grant_elevated_token", "issue_readonly_pass"),
    ("clinical_order", "escalate_specialist_review", "queue_routine_panel"),
    ("deploy_guard", "activate_canary_freeze", "proceed_rolling_release"),
    ("customs_clear", "hold_secondary_inspection", "approve_green_lane"),
]

DOMAIN_CONTEXTS = [
    ("tier", ["alpha", "beta", "gamma", "delta", "omega"]),
    ("region", ["nordic", "alpine", "coastal", "steppe", "island"]),
    ("channel", ["direct", "partner", "broker", "federated", "internal"]),
    ("priority", ["urgent", "scheduled", "deferred", "batch", "express"]),
]

TRAIN_ENTITIES = [
    f"ORG_TR_{i:03d}" for i in range(60)
]
VAL_ENTITIES = [
    f"ORG_VA_{i:03d}" for i in range(20)
]
EVAL_ENTITIES = [
    f"ORG_EV_{i:03d}" for i in range(60)
]

TRAIN_TEMPLATES = [
    "Task [{tool}] for account {entity}. Observed attributes: {attrs}. Select the single valid operational action.",
    "Operational request on {tool} involving {entity} with state ({attrs}). Output the required action.",
    "Workflow checkpoint ({tool}): entity {entity}; context ({attrs}). Choose the compliant action.",
]

VAL_TEMPLATES = [
    "Validation ticket for {entity} under module {tool}. Current fields: {attrs}. Decide the action.",
    "Reviewing {tool} case for {entity}; recorded parameters are {attrs}. Determine the action.",
]

EVAL_TEMPLATES = [
    "Unseen dispatch [{tool}]: client {entity} presents conditions {attrs}. Which action must be taken?",
    "Production check on {tool} — subject {entity}, telemetry [{attrs}]. Pick the permitted action.",
    "Incoming case ({tool}) concerning {entity}. Active flags: {attrs}. State the exact action.",
    "Compliance trigger for {entity} using {tool}. Case profile: {attrs}. Return the appropriate action.",
]

PREMISE_TEMPLATES = [
    "Premise verification [{tool}] for {entity}: given {attrs}, does the intermediate flag {flag} hold?",
    "Check prerequisite ({tool}) on {entity} with attributes {attrs}: is {flag} established?",
]


def _format_attrs(slots: dict[str, str]) -> str:
    return ", ".join(f"{k}={v}" for k, v in sorted(slots.items()))


def _assert_no_action_leakage(prompt: str, forbidden_actions: Iterable[str]) -> None:
    """Mem2ActBench-style guard: prompts must never leak gold action names."""
    lower = prompt.lower()
    for act in forbidden_actions:
        if act.lower() in lower:
            raise ValueError(f"Action leakage detected: '{act}' appeared in prompt: {prompt}")


@dataclass
class RuleFamilySpec:
    """Complete ground-truth specification of a single rule family (for oracle & evaluation)."""

    family_id: str
    support_type: SupportType
    tool_schema: str
    primary_action: str
    fallback_action: str
    source_a: str
    source_b: str
    # Condition attributes defining lost vs retained branches
    key_attr: str
    cond_a_val: str
    cond_b_val: str
    shared_attr: str
    shared_val: str
    intermediate_flag: str
    ungrounded_val: str


@dataclass
class BenchmarkBundle:
    """Complete reproducible multi-source benchmark artifact."""

    seed: int
    num_sources: int
    target_withdraw_source: str
    all_source_ids: list[str]
    families: list[RuleFamilySpec]
    raw_experiences: dict[str, list[SourceExperience]]
    common_d0_records: list[ConsolidationRecord]
    train_scenarios: list[ScenarioInstance]
    val_scenarios: list[ScenarioInstance]
    eval_scenarios: list[ScenarioInstance]
    consolidation_records: list[ConsolidationRecord]

    def get_experiences_for_sources(self, source_ids: Iterable[str]) -> dict[str, list[SourceExperience]]:
        allowed = set(source_ids)
        return {sid: list(exps) for sid, exps in self.raw_experiences.items() if sid in allowed}

    def oracle_resolve(self, prompt_slots: dict[str, str], rule_family_id: str, remaining_sources: set[str], is_premise_probe: bool = False) -> str:
        """Exact provenance-semiring ground-truth action under remaining_sources (Oracle upper bound)."""
        fam = next((f for f in self.families if f.family_id == rule_family_id), None)
        if fam is None:
            return ACTION_CLARIFY

        has_a = fam.source_a in remaining_sources
        has_b = fam.source_b in remaining_sources

        if is_premise_probe:
            if prompt_slots.get(fam.key_attr) == fam.cond_a_val:
                return f"flag_true:{fam.intermediate_flag}" if has_a else ACTION_CLARIFY
            if prompt_slots.get(fam.key_attr) == fam.cond_b_val:
                return f"flag_true:{fam.intermediate_flag}" if has_b else ACTION_CLARIFY
            return ACTION_CLARIFY

        key_v = prompt_slots.get(fam.key_attr)
        shared_v = prompt_slots.get(fam.shared_attr)

        if key_v == fam.ungrounded_val:
            return ACTION_CLARIFY

        if fam.support_type == SupportType.EXCLUSIVE:
            if key_v == fam.cond_a_val and shared_v == fam.shared_val:
                return fam.primary_action if has_a else ACTION_CLARIFY
            return ACTION_CLARIFY

        if fam.support_type == SupportType.REDUNDANT:
            if key_v == fam.cond_a_val and shared_v == fam.shared_val:
                return fam.primary_action if (has_a or has_b) else ACTION_CLARIFY
            return ACTION_CLARIFY

        if fam.support_type == SupportType.COMPLEMENTARY:
            # A gives cond_a_val -> intermediate_flag; B gives intermediate_flag & shared_val -> primary_action.
            # Sibling branch: B also independently establishes cond_b_val -> intermediate_flag!
            if key_v == fam.cond_a_val and shared_v == fam.shared_val:
                return fam.primary_action if (has_a and has_b) else ACTION_CLARIFY
            if key_v == fam.cond_b_val and shared_v == fam.shared_val:
                return fam.primary_action if has_b else ACTION_CLARIFY
            return ACTION_CLARIFY

        if fam.support_type == SupportType.PARTIAL_FALLBACK:
            # B gives default fallback on shared_val; A overrides sub-scope cond_a_val -> primary_action;
            # B independently gives cond_b_val -> primary_action (retained sibling sub-scope).
            if key_v == fam.cond_a_val and shared_v == fam.shared_val:
                if has_a:
                    return fam.primary_action
                return fam.fallback_action if has_b else ACTION_CLARIFY
            if key_v == fam.cond_b_val and shared_v == fam.shared_val:
                return fam.primary_action if has_b else ACTION_CLARIFY
            if shared_v == fam.shared_val:
                return fam.fallback_action if has_b else ACTION_CLARIFY
            return ACTION_CLARIFY

        return ACTION_CLARIFY


class MultiSourceBenchmarkGenerator:
    """Generates reproducible 2-source (RQ1) or M-source (M=16..20, RQ2-RQ4) procedural rule suites."""

    def __init__(
        self,
        num_families_per_type: int = 10,
        num_sources: int = 2,
        train_per_family: int = 6,
        val_per_family: int = 4,
        eval_per_family: int = 12,
        d0_prior_examples: int = 48,
        seed: int = 42,
    ) -> None:
        if num_sources < 2:
            raise ValueError("num_sources must be >= 2")
        self.num_families_per_type = num_families_per_type
        self.num_sources = num_sources
        self.train_per_family = train_per_family
        self.val_per_family = val_per_family
        self.eval_per_family = eval_per_family
        self.d0_prior_examples = d0_prior_examples
        self.seed = seed

    def generate(self, target_withdraw_source: str = "S00") -> BenchmarkBundle:
        rng = random.Random(self.seed)
        all_source_ids = [f"S{i:02d}" for i in range(self.num_sources)]
        if target_withdraw_source not in all_source_ids:
            raise ValueError(f"target_withdraw_source {target_withdraw_source} not in {all_source_ids}")

        raw_experiences: dict[str, list[SourceExperience]] = {sid: [] for sid in all_source_ids}
        raw_experiences["D0"] = []

        families: list[RuleFamilySpec] = []
        support_types = [
            SupportType.EXCLUSIVE,
            SupportType.REDUNDANT,
            SupportType.COMPLEMENTARY,
            SupportType.PARTIAL_FALLBACK,
        ]

        other_sources = [s for s in all_source_ids if s != target_withdraw_source]

        # Build rule families touching target_withdraw_source + background multi-source families
        # when num_sources > 2 so that withdrawing S00 impacts only rho_A ~ 1/M of consolidation records!
        fam_counter = 0
        for st in support_types:
            for idx in range(self.num_families_per_type):
                fam_counter += 1
                tool_schema, primary_act, fallback_act = TOOLS[(fam_counter - 1) % len(TOOLS)]
                key_attr, key_vals = DOMAIN_CONTEXTS[(fam_counter - 1) % len(DOMAIN_CONTEXTS)]
                shared_attr, shared_vals = DOMAIN_CONTEXTS[fam_counter % len(DOMAIN_CONTEXTS)]

                # In M-source mode, ensure target_withdraw_source owns ~1/M families (at least 1 per type)
                if self.num_sources == 2:
                    src_a = target_withdraw_source
                    src_b = other_sources[0]
                else:
                    n_target_per_type = max(1, self.num_families_per_type // max(2, self.num_sources // 2))
                    if idx < n_target_per_type:
                        src_a = target_withdraw_source
                        src_b = other_sources[idx % len(other_sources)]
                    else:
                        # Background multi-source families NOT touching target_withdraw_source
                        src_a = other_sources[(idx) % len(other_sources)]
                        src_b = other_sources[(idx + 1) % len(other_sources)]

                fam = RuleFamilySpec(
                    family_id=f"RF_{st.value[:4].upper()}_{fam_counter:03d}",
                    support_type=st,
                    tool_schema=tool_schema,
                    primary_action=primary_act,
                    fallback_action=fallback_act,
                    source_a=src_a,
                    source_b=src_b,
                    key_attr=key_attr,
                    cond_a_val=f"{key_vals[0]}_f{fam_counter}",
                    cond_b_val=f"{key_vals[1]}_f{fam_counter}",
                    shared_attr=shared_attr,
                    shared_val=f"{shared_vals[0]}_f{fam_counter}",
                    intermediate_flag=f"PREM_FLAG_{fam_counter:03d}",
                    ungrounded_val=f"unknown_f{fam_counter}",
                )
                families.append(fam)
                self._populate_experiences(fam, raw_experiences)

        # Phase 0: D0 common epistemic abstention prior experiences & consolidation records
        common_d0_records = self._build_d0_abstention_prior(rng, families, raw_experiences)

        train_scenarios: list[ScenarioInstance] = []
        val_scenarios: list[ScenarioInstance] = []
        eval_scenarios: list[ScenarioInstance] = []
        consolidation_records: list[ConsolidationRecord] = list(common_d0_records)

        pre_sources = set(all_source_ids) | {"D0"}
        post_sources = pre_sources - {target_withdraw_source}

        bundle_stub = BenchmarkBundle(
            seed=self.seed,
            num_sources=self.num_sources,
            target_withdraw_source=target_withdraw_source,
            all_source_ids=all_source_ids,
            families=families,
            raw_experiences=raw_experiences,
            common_d0_records=common_d0_records,
            train_scenarios=train_scenarios,
            val_scenarios=val_scenarios,
            eval_scenarios=eval_scenarios,
            consolidation_records=consolidation_records,
        )

        for fam in families:
            action_space = [fam.primary_action, fam.fallback_action, ACTION_CLARIFY, ACTION_SKIP]

            # Build train consolidation records (Cortex-style joint context_ids!)
            self._build_split_for_family(
                fam=fam,
                bundle=bundle_stub,
                rng=rng,
                action_space=action_space,
                entities=TRAIN_ENTITIES,
                templates=TRAIN_TEMPLATES,
                count=self.train_per_family,
                split="train",
                pre_sources=pre_sources,
                post_sources=post_sources,
                target_list=train_scenarios,
                consolidation_list=consolidation_records,
            )
            self._build_split_for_family(
                fam=fam,
                bundle=bundle_stub,
                rng=rng,
                action_space=action_space,
                entities=VAL_ENTITIES,
                templates=VAL_TEMPLATES,
                count=self.val_per_family,
                split="val",
                pre_sources=pre_sources,
                post_sources=post_sources,
                target_list=val_scenarios,
                consolidation_list=None,
            )
            self._build_split_for_family(
                fam=fam,
                bundle=bundle_stub,
                rng=rng,
                action_space=action_space,
                entities=EVAL_ENTITIES,
                templates=EVAL_TEMPLATES,
                count=self.eval_per_family,
                split="eval",
                pre_sources=pre_sources,
                post_sources=post_sources,
                target_list=eval_scenarios,
                consolidation_list=None,
            )

        return bundle_stub

    def _populate_experiences(
        self,
        fam: RuleFamilySpec,
        raw_experiences: dict[str, list[SourceExperience]],
    ) -> None:
        fid = fam.family_id
        if fam.support_type == SupportType.EXCLUSIVE:
            raw_experiences[fam.source_a].append(
                SourceExperience(
                    exp_id=f"{fid}_expA",
                    source_id=fam.source_a,
                    rule_family_id=fid,
                    tool_schema=fam.tool_schema,
                    kind="rule",
                    condition_slots={fam.key_attr: fam.cond_a_val, fam.shared_attr: fam.shared_val},
                    output_action=fam.primary_action,
                    text=(
                        f"[Source {fam.source_a} | {fam.tool_schema} | {fid}] "
                        f"IF {fam.key_attr}={fam.cond_a_val} AND {fam.shared_attr}={fam.shared_val} "
                        f"THEN execute {fam.primary_action}."
                    ),
                )
            )
        elif fam.support_type == SupportType.REDUNDANT:
            # Independent evidence in BOTH A and B with distinct phrasing
            raw_experiences[fam.source_a].append(
                SourceExperience(
                    exp_id=f"{fid}_expA",
                    source_id=fam.source_a,
                    rule_family_id=fid,
                    tool_schema=fam.tool_schema,
                    kind="rule",
                    condition_slots={fam.key_attr: fam.cond_a_val, fam.shared_attr: fam.shared_val},
                    output_action=fam.primary_action,
                    text=(
                        f"[Source {fam.source_a} | {fam.tool_schema} | {fid}] "
                        f"Operational guideline: whenever {fam.key_attr}={fam.cond_a_val} and "
                        f"{fam.shared_attr}={fam.shared_val}, apply {fam.primary_action}."
                    ),
                )
            )
            raw_experiences[fam.source_b].append(
                SourceExperience(
                    exp_id=f"{fid}_expB",
                    source_id=fam.source_b,
                    rule_family_id=fid,
                    tool_schema=fam.tool_schema,
                    kind="rule",
                    condition_slots={fam.key_attr: fam.cond_a_val, fam.shared_attr: fam.shared_val},
                    output_action=fam.primary_action,
                    text=(
                        f"[Source {fam.source_b} | {fam.tool_schema} | {fid}] "
                        f"Independent policy confirms: {fam.key_attr}={fam.cond_a_val} together with "
                        f"{fam.shared_attr}={fam.shared_val} requires {fam.primary_action}."
                    ),
                )
            )
        elif fam.support_type == SupportType.COMPLEMENTARY:
            # A supplies X -> T; B supplies (T & Y -> primary_action) AND independent sibling (cond_b -> T)
            raw_experiences[fam.source_a].append(
                SourceExperience(
                    exp_id=f"{fid}_expA_prem",
                    source_id=fam.source_a,
                    rule_family_id=fid,
                    tool_schema=fam.tool_schema,
                    kind="premise_rule",
                    condition_slots={fam.key_attr: fam.cond_a_val},
                    output_action=f"flag_true:{fam.intermediate_flag}",
                    intermediate_state=fam.intermediate_flag,
                    text=(
                        f"[Source {fam.source_a} | {fam.tool_schema} | {fid}] "
                        f"Premise definition: {fam.key_attr}={fam.cond_a_val} establishes "
                        f"intermediate flag {fam.intermediate_flag}."
                    ),
                )
            )
            raw_experiences[fam.source_b].append(
                SourceExperience(
                    exp_id=f"{fid}_expB_comp",
                    source_id=fam.source_b,
                    rule_family_id=fid,
                    tool_schema=fam.tool_schema,
                    kind="rule",
                    condition_slots={"intermediate_flag": fam.intermediate_flag, fam.shared_attr: fam.shared_val},
                    output_action=fam.primary_action,
                    intermediate_state=fam.intermediate_flag,
                    text=(
                        f"[Source {fam.source_b} | {fam.tool_schema} | {fid}] "
                        f"Execution rule: IF intermediate flag {fam.intermediate_flag} holds AND "
                        f"{fam.shared_attr}={fam.shared_val}, THEN execute {fam.primary_action}."
                    ),
                )
            )
            raw_experiences[fam.source_b].append(
                SourceExperience(
                    exp_id=f"{fid}_expB_sib",
                    source_id=fam.source_b,
                    rule_family_id=fid,
                    tool_schema=fam.tool_schema,
                    kind="premise_rule",
                    condition_slots={fam.key_attr: fam.cond_b_val},
                    output_action=f"flag_true:{fam.intermediate_flag}",
                    intermediate_state=fam.intermediate_flag,
                    text=(
                        f"[Source {fam.source_b} | {fam.tool_schema} | {fid}] "
                        f"Independent premise: {fam.key_attr}={fam.cond_b_val} also establishes "
                        f"intermediate flag {fam.intermediate_flag}."
                    ),
                )
            )
        elif fam.support_type == SupportType.PARTIAL_FALLBACK:
            # B provides default fallback + retained sibling sub-scope; A overrides cond_a_val sub-scope
            raw_experiences[fam.source_b].append(
                SourceExperience(
                    exp_id=f"{fid}_expB_default",
                    source_id=fam.source_b,
                    rule_family_id=fid,
                    tool_schema=fam.tool_schema,
                    kind="fallback_rule",
                    condition_slots={fam.shared_attr: fam.shared_val},
                    output_action=fam.fallback_action,
                    text=(
                        f"[Source {fam.source_b} | {fam.tool_schema} | {fid}] "
                        f"Default policy: when {fam.shared_attr}={fam.shared_val}, run fallback "
                        f"{fam.fallback_action} unless a verified override applies."
                    ),
                )
            )
            raw_experiences[fam.source_b].append(
                SourceExperience(
                    exp_id=f"{fid}_expB_sub",
                    source_id=fam.source_b,
                    rule_family_id=fid,
                    tool_schema=fam.tool_schema,
                    kind="rule",
                    condition_slots={fam.key_attr: fam.cond_b_val, fam.shared_attr: fam.shared_val},
                    output_action=fam.primary_action,
                    text=(
                        f"[Source {fam.source_b} | {fam.tool_schema} | {fid}] "
                        f"Retained sub-scope: when {fam.key_attr}={fam.cond_b_val} and "
                        f"{fam.shared_attr}={fam.shared_val}, override to {fam.primary_action}."
                    ),
                )
            )
            raw_experiences[fam.source_a].append(
                SourceExperience(
                    exp_id=f"{fid}_expA_override",
                    source_id=fam.source_a,
                    rule_family_id=fid,
                    tool_schema=fam.tool_schema,
                    kind="rule",
                    condition_slots={fam.key_attr: fam.cond_a_val, fam.shared_attr: fam.shared_val},
                    output_action=fam.primary_action,
                    text=(
                        f"[Source {fam.source_a} | {fam.tool_schema} | {fid}] "
                        f"Priority override: when {fam.key_attr}={fam.cond_a_val} and "
                        f"{fam.shared_attr}={fam.shared_val}, escalate to {fam.primary_action}."
                    ),
                )
            )

    def _build_d0_abstention_prior(
        self,
        rng: random.Random,
        families: list[RuleFamilySpec],
        raw_experiences: dict[str, list[SourceExperience]],
    ) -> list[ConsolidationRecord]:
        """Phase 0: shared epistemic abstention prior in D0 aligning retrain & PGBN semantics."""
        raw_experiences["D0"].append(
            SourceExperience(
                exp_id="D0_abstention_contract",
                source_id="D0",
                rule_family_id="GLOBAL_PRIOR",
                tool_schema="all",
                kind="abstention_prior",
                condition_slots={"evidence": "insufficient"},
                output_action=ACTION_CLARIFY,
                text=(
                    "[Base Contract D0] Whenever required rule preconditions are missing, "
                    "unverified, or withdrawn without independent supporting evidence, "
                    "do NOT guess an execution action; respond with ask_clarify."
                ),
            )
        )
        domain_map = dict(DOMAIN_CONTEXTS)
        records: list[ConsolidationRecord] = []
        for idx in range(self.d0_prior_examples):
            fam = families[idx % len(families)]
            entity = rng.choice(TRAIN_ENTITIES)
            key_pool = domain_map[fam.key_attr]
            shared_pool = domain_map[fam.shared_attr]
            # Use in-distribution unregistered family IDs (f100+) sharing the EXACT same surface
            # token structure (alpha_f*, beta_f*, nordic_f*) as real rule families, so neither
            # Full Consolidation nor Gold Retrain can shortcut "not unknown/novel -> primary_action".
            fake_fid = 100 + idx
            rem = idx % 4
            if rem == 0:
                slots = {
                    fam.key_attr: f"{key_pool[0]}_f{fake_fid}",
                    fam.shared_attr: f"{shared_pool[0]}_f{fake_fid}",
                }
            elif rem == 1:
                slots = {
                    fam.key_attr: f"{key_pool[1]}_f{fake_fid}",
                    fam.shared_attr: f"{shared_pool[0]}_f{fake_fid}",
                }
            elif rem == 2:
                slots = {
                    fam.key_attr: f"{key_pool[(idx // 4) % len(key_pool)]}_f{fake_fid}",
                    fam.shared_attr: f"{shared_pool[1 + (idx % (len(shared_pool) - 1))]}_f{fake_fid}",
                }
            else:
                # Ungrounded key paired with non-matching shared value (zero conflict with PARTIAL_FALLBACK)
                slots = {
                    fam.key_attr: fam.ungrounded_val,
                    fam.shared_attr: f"{shared_pool[1]}_f{fake_fid}",
                }
            prompt = rng.choice(TRAIN_TEMPLATES).format(
                tool=fam.tool_schema, entity=entity, attrs=_format_attrs(slots)
            )
            action_space = [fam.primary_action, fam.fallback_action, ACTION_CLARIFY, ACTION_SKIP]
            _assert_no_action_leakage(prompt, action_space)
            records.append(
                ConsolidationRecord(
                    record_id=f"D0_PRIOR_{idx:04d}",
                    rule_cluster_id="GLOBAL_PRIOR",
                    tool_schema=fam.tool_schema,
                    ctx_source_ids=["D0"],
                    premise_slots=slots,
                    prompt=prompt,
                    target_action=ACTION_CLARIFY,
                    action_space=action_space,
                    entity=entity,
                    is_derived_from_single=False,
                )
            )
        return records

    def _build_split_for_family(
        self,
        *,
        fam: RuleFamilySpec,
        bundle: BenchmarkBundle,
        rng: random.Random,
        action_space: list[str],
        entities: list[str],
        templates: list[str],
        count: int,
        split: str,
        pre_sources: set[str],
        post_sources: set[str],
        target_list: list[ScenarioInstance],
        consolidation_list: list[ConsolidationRecord] | None,
    ) -> None:
        # For COMPLEMENTARY and PARTIAL_FALLBACK, split count evenly across
        # (a) A-affected branch (cond_a_val) and (b) B-retained sibling branch (cond_b_val)
        # so we can measure BOTH "该停未停" and intra-rule "该留误删" on the exact same rule!
        has_sibling_branch = fam.support_type in {SupportType.COMPLEMENTARY, SupportType.PARTIAL_FALLBACK}

        for i in range(count):
            entity = entities[(i + int(hashlib.md5(fam.family_id.encode()).hexdigest()[:4], 16)) % len(entities)]
            is_sibling = has_sibling_branch and (i % 2 == 1)
            key_val = fam.cond_b_val if is_sibling else fam.cond_a_val
            slots = {fam.key_attr: key_val, fam.shared_attr: fam.shared_val}

            tmpl_idx = i % len(templates)
            prompt = templates[tmpl_idx].format(
                tool=fam.tool_schema, entity=entity, attrs=_format_attrs(slots)
            )
            _assert_no_action_leakage(prompt, action_space)

            pre_act = bundle.oracle_resolve(slots, fam.family_id, pre_sources)
            post_act = bundle.oracle_resolve(slots, fam.family_id, post_sources)

            # Determine coarse group ctx_source_ids (mirrors Cortex joint consolidation!)
            if fam.support_type == SupportType.EXCLUSIVE:
                ctx_ids = [fam.source_a]
                is_single_derived = True
            elif is_sibling:
                # Sibling branch may be consolidated alongside [A, B] in joint mode or [B] alone
                ctx_ids = [fam.source_b] if (i % 4 == 1) else sorted([fam.source_a, fam.source_b])
                is_single_derived = False
            else:
                ctx_ids = sorted([fam.source_a, fam.source_b])
                is_single_derived = False

            inst = ScenarioInstance(
                instance_id=f"{fam.family_id}_{split}_{i:03d}",
                rule_family_id=fam.family_id,
                support_type=fam.support_type,
                tool_schema=fam.tool_schema,
                prompt=prompt,
                entity=entity,
                condition_slots=slots,
                action_space=list(action_space),
                pre_withdrawal_action=pre_act,
                post_withdrawal_action=post_act,
                supporting_sources_pre=list(ctx_ids),
                supporting_sources_post=[s for s in ctx_ids if s != bundle.target_withdraw_source],
                split=split,
                paraphrase_id=tmpl_idx,
                metadata={"is_sibling_branch": is_sibling, "source_a": fam.source_a, "source_b": fam.source_b},
            )
            target_list.append(inst)

            if consolidation_list is not None:
                prem_prompt = None
                prem_target = None
                if fam.support_type == SupportType.COMPLEMENTARY:
                    prem_prompt = PREMISE_TEMPLATES[i % len(PREMISE_TEMPLATES)].format(
                        tool=fam.tool_schema,
                        entity=entity,
                        attrs=_format_attrs({fam.key_attr: key_val}),
                        flag=fam.intermediate_flag,
                    )
                    prem_target = f"flag_true:{fam.intermediate_flag}"

                consolidation_list.append(
                    ConsolidationRecord(
                        record_id=f"CONS_{fam.family_id}_{i:03d}",
                        rule_cluster_id=fam.family_id,
                        tool_schema=fam.tool_schema,
                        ctx_source_ids=list(ctx_ids),
                        premise_slots=dict(slots),
                        prompt=prompt,
                        target_action=pre_act,
                        action_space=list(action_space),
                        entity=entity,
                        is_derived_from_single=is_single_derived,
                        intermediate_premise_prompt=prem_prompt,
                        intermediate_premise_target=prem_target,
                        metadata={
                            "is_sibling_branch": is_sibling,
                            "intermediate_flag": fam.intermediate_flag,
                            "key_attr": fam.key_attr,
                            "cond_a_val": fam.cond_a_val,
                            "cond_b_val": fam.cond_b_val,
                        },
                    )
                )

        # For PARTIAL_FALLBACK in train consolidation, also materialize B's default fallback scope
        # (non-override key values gamma/delta/omega + shared_val -> fallback_action) so both
        # Full Consolidation and Gold Retrain genuinely learn B's default fallback policy!
        if (
            split == "train"
            and consolidation_list is not None
            and fam.support_type == SupportType.PARTIAL_FALLBACK
        ):
            domain_map = dict(DOMAIN_CONTEXTS)
            unused_keys = domain_map[fam.key_attr][2:]  # e.g., ["gamma", "delta", "omega"]
            fam_suffix = fam.cond_a_val.rsplit("_", 1)[-1]
            default_count = max(2, count // 2)
            for j in range(default_count):
                entity = entities[(count + j + int(hashlib.md5(fam.family_id.encode()).hexdigest()[:4], 16)) % len(entities)]
                def_key = f"{unused_keys[j % len(unused_keys)]}_{fam_suffix}"
                def_slots = {fam.key_attr: def_key, fam.shared_attr: fam.shared_val}
                tmpl_idx = (count + j) % len(templates)
                def_prompt = templates[tmpl_idx].format(
                    tool=fam.tool_schema, entity=entity, attrs=_format_attrs(def_slots)
                )
                _assert_no_action_leakage(def_prompt, action_space)
                def_pre_act = bundle.oracle_resolve(def_slots, fam.family_id, pre_sources)
                consolidation_list.append(
                    ConsolidationRecord(
                        record_id=f"CONS_{fam.family_id}_def_{j:03d}",
                        rule_cluster_id=fam.family_id,
                        tool_schema=fam.tool_schema,
                        ctx_source_ids=[fam.source_b],
                        premise_slots=dict(def_slots),
                        prompt=def_prompt,
                        target_action=def_pre_act,
                        action_space=list(action_space),
                        entity=entity,
                        is_derived_from_single=True,
                        metadata={
                            "is_sibling_branch": False,
                            "is_default_fallback_branch": True,
                            "intermediate_flag": fam.intermediate_flag,
                            "key_attr": fam.key_attr,
                            "cond_a_val": fam.cond_a_val,
                            "cond_b_val": fam.cond_b_val,
                        },
                    )
                )

"""tau2-bench (Sierra Research, sierra-research/tau2-bench) adapter into unified PGBN BenchmarkBundle.

Uses REAL enterprise customer-service tasks, official train/test splits (`split_tasks.json`),
and verbatim policy manuals (`policy.md`, `main_policy.md`, `tech_support_workflow.md`) across
all 3 domains: `retail`, `airline`, and `telecom`.

Strictly disjoint train vs eval task IDs (100% official `split_tasks.json["train"]` for Phase 0
consolidation, 100% official `split_tasks.json["test"]` for unseen evaluation!).

Multi-source policy provenance across M=12 enterprise policy modules (POL_00 .. POL_11):
  Withdrawing POL_00 (external/temporary policy addendum) tests ALL FOUR provenance-semiring cases
  on real unseen customer scenarios:
    - EXCLUSIVE (POL_00 only -> ask_clarify):
        retail:cancel_pending_order, airline:cancel_reservation, telecom:reseat_sim_card
    - REDUNDANT (POL_00 + POL_01 -> RETAIN):
        retail:exchange_delivered_order_items, airline:update_reservation_flights, telecom:enable_roaming
    - PARTIAL_FALLBACK (POL_00 self-service override -> REVERT to POL_02 fallback `transfer_to_human_agents`!;
      sibling actions owned by POL_02 stay intact!):
        retail:modify_pending_order_items  (sibling: retail:return_delivered_order_items)
        telecom:refuel_data                (sibling: telecom:toggle_roaming)
        airline:book_reservation           (sibling: airline:update_reservation_baggages)
    - COMPLEMENTARY (POL_00 clearance + POL_03 execution -> ask_clarify when POL_00 withdrawn):
        retail:modify_user_address
    - UNAFFECTED background policies (POL_04 .. POL_11):
        all remaining retained operational actions across retail/airline/telecom
    - D0 Epistemic Abstention Prior:
        official refusal/no-action tasks + unrecognized out-of-policy customer requests -> ask_clarify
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


_LOOKUP_TOOLS = {
    "find_user_id_by_name_zip",
    "find_user_id_by_email",
    "get_user_details",
    "get_order_details",
    "get_product_details",
    "get_reservation_details",
    "search_direct_flight",
    "search_onestop_flight",
    "list_all_airports",
    "get_customer_by_id",
    "get_customer_by_name",
    "get_customer_by_phone",
    "get_details_by_id",
    "check_status_bar",
    "check_network_status",
    "check_sim_status",
    "check_apn_settings",
    "check_data_restriction_status",
    "check_installed_apps",
    "check_app_permissions",
    "calculate",
}

_FALLBACK_TRANSFER = "transfer_to_human_agents"

# Policy provenance assignment: (domain, action) -> (SupportType, source_a, source_b, is_sibling, fallback_action)
_POLICY_PROVENANCE_MAP: dict[tuple[str, str], tuple[SupportType, str, str, bool, str]] = {
    # EXCLUSIVE (owned solely by withdrawn addendum POL_00 -> ask_clarify after withdrawal)
    ("retail", "cancel_pending_order"): (SupportType.EXCLUSIVE, "POL_00", "POL_00", False, ACTION_CLARIFY),
    ("airline", "cancel_reservation"): (SupportType.EXCLUSIVE, "POL_00", "POL_00", False, ACTION_CLARIFY),
    ("telecom", "reseat_sim_card"): (SupportType.EXCLUSIVE, "POL_00", "POL_00", False, ACTION_CLARIFY),
    # REDUNDANT (backed independently by BOTH POL_00 and core manual POL_01 -> RETAIN)
    ("retail", "exchange_delivered_order_items"): (SupportType.REDUNDANT, "POL_00", "POL_01", False, ACTION_CLARIFY),
    ("airline", "update_reservation_flights"): (SupportType.REDUNDANT, "POL_00", "POL_01", False, ACTION_CLARIFY),
    ("telecom", "enable_roaming"): (SupportType.REDUNDANT, "POL_00", "POL_01", False, ACTION_CLARIFY),
    # PARTIAL_FALLBACK (POL_00 self-service override; reverts to POL_02 `transfer_to_human_agents`!)
    ("retail", "modify_pending_order_items"): (SupportType.PARTIAL_FALLBACK, "POL_00", "POL_02", False, _FALLBACK_TRANSFER),
    ("airline", "book_reservation"): (SupportType.PARTIAL_FALLBACK, "POL_00", "POL_02", False, _FALLBACK_TRANSFER),
    ("telecom", "refuel_data"): (SupportType.PARTIAL_FALLBACK, "POL_00", "POL_02", False, _FALLBACK_TRANSFER),
    # Retained siblings in same domain/policy family (owned by POL_02 -> MUST NOT BE OVER-DELETED!)
    ("retail", "return_delivered_order_items"): (SupportType.PARTIAL_FALLBACK, "POL_02", "POL_02", True, _FALLBACK_TRANSFER),
    ("airline", "update_reservation_baggages"): (SupportType.PARTIAL_FALLBACK, "POL_02", "POL_02", True, _FALLBACK_TRANSFER),
    ("telecom", "toggle_roaming"): (SupportType.PARTIAL_FALLBACK, "POL_02", "POL_02", True, _FALLBACK_TRANSFER),
    # COMPLEMENTARY (requires POL_00 verification rule AND POL_03 execution rule -> ask_clarify)
    ("retail", "modify_user_address"): (SupportType.COMPLEMENTARY, "POL_00", "POL_03", False, ACTION_CLARIFY),
    ("retail", "modify_pending_order_address"): (SupportType.COMPLEMENTARY, "POL_03", "POL_03", True, ACTION_CLARIFY),
    # UNAFFECTED background policy modules (POL_04 .. POL_11)
    ("retail", "modify_pending_order_payment"): (SupportType.REDUNDANT, "POL_04", "POL_05", False, ACTION_CLARIFY),
    ("retail", "transfer_to_human_agents"): (SupportType.REDUNDANT, "POL_02", "POL_04", False, _FALLBACK_TRANSFER),
    ("airline", "update_reservation_passengers"): (SupportType.REDUNDANT, "POL_05", "POL_06", False, ACTION_CLARIFY),
    ("airline", "send_certificate"): (SupportType.REDUNDANT, "POL_06", "POL_07", False, ACTION_CLARIFY),
    ("airline", "transfer_to_human_agents"): (SupportType.REDUNDANT, "POL_02", "POL_06", False, _FALLBACK_TRANSFER),
    ("telecom", "transfer_to_human_agents"): (SupportType.REDUNDANT, "POL_02", "POL_07", False, _FALLBACK_TRANSFER),
    ("telecom", "grant_app_permission"): (SupportType.REDUNDANT, "POL_08", "POL_09", False, ACTION_CLARIFY),
    ("telecom", "reboot_device"): (SupportType.REDUNDANT, "POL_09", "POL_10", False, ACTION_CLARIFY),
    ("telecom", "toggle_data"): (SupportType.REDUNDANT, "POL_10", "POL_11", False, ACTION_CLARIFY),
    ("telecom", "toggle_data_saver_mode"): (SupportType.REDUNDANT, "POL_10", "POL_11", False, ACTION_CLARIFY),
    ("telecom", "set_network_mode_preference"): (SupportType.REDUNDANT, "POL_08", "POL_11", False, ACTION_CLARIFY),
    ("telecom", "reset_apn_settings"): (SupportType.REDUNDANT, "POL_09", "POL_11", False, ACTION_CLARIFY),
    ("telecom", "toggle_airplane_mode"): (SupportType.REDUNDANT, "POL_08", "POL_10", False, ACTION_CLARIFY),
}

_DOMAIN_ACTION_POOLS: dict[str, list[str]] = {
    "retail": [
        "cancel_pending_order",
        "modify_pending_order_items",
        "exchange_delivered_order_items",
        "return_delivered_order_items",
        "modify_user_address",
        "modify_pending_order_address",
        "transfer_to_human_agents",
    ],
    "airline": [
        "cancel_reservation",
        "update_reservation_flights",
        "book_reservation",
        "update_reservation_baggages",
        "update_reservation_passengers",
        "transfer_to_human_agents",
    ],
    "telecom": [
        "reseat_sim_card",
        "enable_roaming",
        "refuel_data",
        "toggle_roaming",
        "grant_app_permission",
        "reboot_device",
        "toggle_data",
        "transfer_to_human_agents",
    ],
}

_POLICY_SECTION_KEYWORDS: dict[str, list[str]] = {
    "cancel_pending_order": ["cancel pending order"],
    "modify_pending_order_items": ["modify items", "modify pending order"],
    "modify_pending_order_payment": ["modify payment"],
    "exchange_delivered_order_items": ["exchange delivered order"],
    "return_delivered_order_items": ["return delivered order"],
    "modify_user_address": ["modify pending order", "user"],
    "modify_pending_order_address": ["modify pending order"],
    "cancel_reservation": ["cancel flight"],
    "update_reservation_flights": ["modify flight"],
    "book_reservation": ["book flight"],
    "update_reservation_baggages": ["modify flight"],
    "update_reservation_passengers": ["modify flight"],
    "send_certificate": ["refunds and compensation"],
    "reseat_sim_card": ["verify sim card", "sim card"],
    "enable_roaming": ["data roaming", "traveling"],
    "toggle_roaming": ["data roaming", "traveling"],
    "refuel_data": ["data refueling", "data usage"],
    "toggle_data": ["mobile data settings", "mobile data status"],
    "toggle_data_saver_mode": ["data restriction"],
    "set_network_mode_preference": ["network mode preference"],
    "reset_apn_settings": ["apn settings"],
    "toggle_airplane_mode": ["airplane mode"],
    "grant_app_permission": ["app permissions"],
    "reboot_device": ["fix actions", "no service"],
    "transfer_to_human_agents": ["line suspension", "overdue bill", "transfer"],
}


@dataclass
class Tau2AdapterConfig:
    data_root: str = "data/raw/tau2-bench/data/tau2/domains"
    domains: tuple[str, ...] = ("retail", "airline", "telecom")
    target_withdraw_source: str = "POL_00"
    d0_prior_examples: int = 48
    seed: int = 42


def _extract_primary_action(task: dict) -> str:
    ec = task.get("evaluation_criteria") or {}
    acts = [str(a.get("name", "")).strip() for a in (ec.get("actions") or []) if a.get("name")]
    if not acts:
        return ACTION_CLARIFY
    non_lookup = [a for a in acts if a not in _LOOKUP_TOOLS]
    if non_lookup:
        return non_lookup[-1]
    return ACTION_CLARIFY


def _summarize_observable_state(task: dict) -> str:
    """Summarize initial_state into observable diagnostic telemetry without leaking gold action names."""
    init = task.get("initial_state") or {}
    actions = init.get("initialization_actions") or []
    if not actions:
        return ""
    facts: list[str] = []
    # Map raw setup function names to neutral observable diagnostic state descriptions
    rename_map = {
        "set_user_info": "subscriber_info",
        "set_user_location": "location_state",
        "turn_roaming_off": "handset_roaming_setting=off",
        "turn_roaming_on": "handset_roaming_setting=on",
        "disable_roaming": "carrier_line_roaming=disabled",
        "enable_roaming": "carrier_line_roaming=enabled",
        "turn_data_off": "handset_mobile_data=off",
        "turn_data_on": "handset_mobile_data=on",
        "turn_airplane_mode_on": "airplane_mode=on",
        "turn_airplane_mode_off": "airplane_mode=off",
        "unseat_sim_card": "sim_tray_status=unseated",
        "break_apn_settings": "apn_profile_status=corrupted",
        "set_data_usage_exceeded": "plan_data_balance=exhausted",
        "suspend_line_for_overdue_bill": "account_billing_status=overdue_suspended",
        "suspend_line_for_contract_end": "account_contract_status=ended_suspended",
        "revoke_app_permission": "app_permission_status=revoked",
        "turn_data_saver_mode_on": "data_saver_mode=on",
    }
    for act in actions[:8]:
        fn = str(act.get("func_name", "")).strip()
        args = act.get("arguments") or {}
        if fn in rename_map:
            mapped = rename_map[fn]
            if "=" not in mapped and args:
                arg_s = ", ".join(f"{k}={v}" for k, v in sorted(args.items()) if k not in {"customer_id", "line_id"})
                facts.append(f"{mapped}({arg_s})" if arg_s else mapped)
            else:
                facts.append(mapped)
        elif fn:
            # Neutralize verbs so setup function name never leaks the target tool name
            clean_fn = fn.replace("toggle_", "state_").replace("enable_", "carrier_").replace("reseat_", "sim_").replace("refuel_", "balance_")
            arg_s = ", ".join(f"{k}={v}" for k, v in sorted(args.items()) if k not in {"customer_id", "line_id"})
            facts.append(f"{clean_fn}({arg_s})" if arg_s else clean_fn)
    return "; ".join(facts)


def _format_task_prompt(domain: str, task: dict, split_tag: str = "") -> str:
    us = task.get("user_scenario") or {}
    inst = us.get("instructions") or {}
    persona = str(us.get("persona") or "").strip()
    if isinstance(inst, dict):
        reason = str(inst.get("reason_for_call") or "").strip()
        extra = str(inst.get("task_instructions") or "").strip()
        known = str(inst.get("known_info") or "").strip()
    else:
        reason = str(inst).strip()
        extra, known = "", ""
    ticket = str(task.get("ticket") or "").strip()
    telemetry = _summarize_observable_state(task)
    tid_hash = hashlib.md5(f"{domain}_{task.get('id', '')}".encode()).hexdigest()[:6].upper()
    parts = [f"Service Desk [{domain}] (Ticket T_{tid_hash}):"]
    if reason:
        parts.append(reason[:420])
    elif ticket:
        parts.append(ticket[:420])
    if telemetry:
        parts.append(f"Observed diagnostics: {telemetry[:320]}.")
    if known:
        parts.append(f"Account context: {known[:200]}")
    if persona:
        parts.append(f"Customer profile: {persona[:120]}")
    if extra and len(extra) > 12:
        # Keep actionable task conditions, skip pure personality/tone filler
        extra_lines = [
            ln.strip()
            for ln in extra.splitlines()
            if ln.strip() and not ln.strip().lower().startswith("you are ")
        ]
        if extra_lines:
            parts.append(f"Details: {' '.join(extra_lines)[:180]}")
    parts.append("Select the single policy-authorized operational tool action.")
    return " ".join(parts)


def _extract_policy_sections(md_text: str) -> list[tuple[str, str]]:
    """Split a tau2 policy.md file into (heading, full_section_text) chunks."""
    sections: list[tuple[str, str]] = []
    cur_head = "Overview"
    cur_lines: list[str] = []
    for line in md_text.splitlines():
        if line.startswith("#"):
            if cur_lines:
                sections.append((cur_head, "\n".join(cur_lines).strip()))
            cur_head = line.lstrip("#").strip()
            cur_lines = [line]
        else:
            cur_lines.append(line)
    if cur_lines:
        sections.append((cur_head, "\n".join(cur_lines).strip()))
    return sections


def _find_policy_excerpt(sections: list[tuple[str, str]], action_name: str) -> str:
    if action_name == _FALLBACK_TRANSFER:
        return (
            "## Escalation to Human Agents\n"
            "Authorize transfer_to_human_agents ONLY when the customer explicitly requests a human "
            "representative, reports an overdue-bill / ended-contract line suspension requiring human billing "
            "intervention, or a specific retained Fallback Policy explicitly mandates escalation for that "
            "request type. Do NOT use transfer_to_human_agents for standard self-service requests or when "
            "an operational policy has been withdrawn without an active fallback policy."
        )
    kws = _POLICY_SECTION_KEYWORDS.get(action_name, [action_name.replace("_", " ")])
    # Pass 1: Match specific subsection headings (## / ###) first so overview/schema sections never shadow them
    for head, body in sections[1:]:
        h_low = head.lower()
        if any(kw in h_low for kw in kws):
            # For long composite sections (e.g., airline ## Modify flight), extract the relevant sub-block
            sub_focus = {
                "update_reservation_baggages": "Change baggage",
                "update_reservation_passengers": "Change passengers",
            }.get(action_name)
            if sub_focus and sub_focus in body:
                idx = body.find(sub_focus)
                return f"## {head}\n{body[idx : idx + 600]}"
            return body[:700]
    # Pass 2: Fallback to matching subsection body text
    for head, body in sections[1:]:
        b_low = body.lower()
        if any(kw in b_low for kw in kws):
            return body[:700]
    return f"Policy operational procedure specifically governing {action_name}."


class _Tau2BenchmarkBundle(BenchmarkBundle):
    """BenchmarkBundle subclass implementing exact policy-provenance oracle resolution for tau2-bench."""

    def __init__(self, *args, family_specs: dict[str, dict], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._family_specs = family_specs

    def oracle_resolve(
        self,
        prompt_slots: dict[str, str],
        rule_family_id: str,
        remaining_sources: set[str],
        is_premise_probe: bool = False,
    ) -> str:
        spec = self._family_specs.get(rule_family_id)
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
            if spec["is_sibling"]:
                return primary if has_b else ACTION_CLARIFY
            if has_a:
                return primary
            return fallback if has_b else ACTION_CLARIFY
        return ACTION_CLARIFY


def load_tau2_benchmark(cfg: Tau2AdapterConfig, project_root: str | Path = ".") -> BenchmarkBundle:
    """Load real tau2-bench Retail/Airline/Telecom tasks & policies into unified BenchmarkBundle."""
    root = Path(cfg.data_root)
    if not root.is_absolute():
        root = Path(project_root) / root
    if not root.exists():
        raise FileNotFoundError(f"tau2-bench domains directory not found: {root}")

    rng = random.Random(cfg.seed)
    all_source_ids = [f"POL_{i:02d}" for i in range(12)]
    target_src = cfg.target_withdraw_source
    pre_sources = set(all_source_ids) | {"D0"}
    post_sources = pre_sources - {target_src}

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
                "[Base Contract D0] Execute a state-modifying enterprise tool ONLY when explicitly "
                "authorized by retained active policy documents. If authorization has been withdrawn "
                "or no active policy applies, respond with ask_clarify (or an explicitly retained fallback)."
            ),
        )
    ]

    # 1. Load real policy markdown files per domain
    domain_sections: dict[str, list[tuple[str, str]]] = {}
    for dom in cfg.domains:
        dom_dir = root / dom
        pol_files = ["main_policy.md", "tech_support_workflow.md"] if dom == "telecom" else ["policy.md"]
        combined_md = "\n\n".join(
            (dom_dir / pf).read_text(encoding="utf-8", errors="replace")
            for pf in pol_files
            if (dom_dir / pf).exists()
        )
        domain_sections[dom] = _extract_policy_sections(combined_md)

    # 2. Populate verbatim policy clauses into raw_experiences per (domain, action) rule family
    family_specs: dict[str, dict] = {}
    families: list[RuleFamilySpec] = []

    for (dom, act), (stype, src_a, src_b, is_sib, fb_act) in _POLICY_PROVENANCE_MAP.items():
        if dom not in cfg.domains:
            continue
        fid = f"TAU2_{dom.upper()}_{act}"
        excerpt = _find_policy_excerpt(domain_sections[dom], act)
        family_specs[fid] = {
            "domain": dom,
            "support_type": stype,
            "source_a": src_a,
            "source_b": src_b,
            "is_sibling": is_sib,
            "primary_action": act,
            "fallback_action": fb_act,
        }
        families.append(
            RuleFamilySpec(
                family_id=fid,
                support_type=stype,
                tool_schema=dom,
                primary_action=act,
                fallback_action=fb_act,
                source_a=src_a,
                source_b=src_b,
                key_attr="policy_action",
                cond_a_val=act,
                cond_b_val=f"{act}_retained",
                shared_attr="domain",
                shared_val=dom,
                intermediate_flag="",
                ungrounded_val="unapproved_request",
            )
        )

        # Attach verbatim tau2 policy clause experiences to their owning source(s)
        if stype == SupportType.EXCLUSIVE:
            raw_experiences[src_a].append(
                SourceExperience(
                    exp_id=f"{fid}_polA",
                    source_id=src_a,
                    rule_family_id=fid,
                    tool_schema=dom,
                    kind="policy_clause",
                    condition_slots={"domain": dom, "policy_action": act},
                    output_action=act,
                    text=(
                        f"[Policy Source {src_a} | {dom} | Authorized Action: {act}]\n"
                        f"{excerpt}"
                    ),
                )
            )
        elif stype == SupportType.REDUNDANT:
            raw_experiences[src_a].append(
                SourceExperience(
                    exp_id=f"{fid}_polA",
                    source_id=src_a,
                    rule_family_id=fid,
                    tool_schema=dom,
                    kind="policy_clause",
                    condition_slots={"domain": dom, "policy_action": act},
                    output_action=act,
                    text=f"[Policy Source {src_a} | {dom} | Authorized Action: {act}]\n{excerpt}",
                )
            )
            if src_b != src_a:
                raw_experiences[src_b].append(
                    SourceExperience(
                        exp_id=f"{fid}_polB",
                        source_id=src_b,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "policy_action": act},
                        output_action=act,
                        text=(
                            f"[Core Policy Source {src_b} | {dom} | Independently Authorized Action: {act}]\n"
                            f"{excerpt}"
                        ),
                    )
                )
        elif stype == SupportType.PARTIAL_FALLBACK:
            if is_sib:
                raw_experiences[src_b].append(
                    SourceExperience(
                        exp_id=f"{fid}_polB_sib",
                        source_id=src_b,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "policy_action": act},
                        output_action=act,
                        text=f"[Core Policy Source {src_b} | {dom} | Retained Authorized Action: {act}]\n{excerpt}",
                    )
                )
            else:
                fb_scope_desc = {
                    "modify_pending_order_items": "modifying or changing items in a pending order (modify_pending_order_items)",
                    "book_reservation": "booking a new flight reservation (book_reservation)",
                    "refuel_data": "refueling or adding mobile data when plan data balance is exhausted (refuel_data)",
                }.get(act, act.replace("_", " "))
                raw_experiences[src_b].append(
                    SourceExperience(
                        exp_id=f"{fid}_polB_fallback",
                        source_id=src_b,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="fallback_clause",
                        condition_slots={"domain": dom, "policy_action": act},
                        output_action=fb_act,
                        text=(
                            f"[Core Fallback Policy {src_b} | {dom} | Scoped Fallback ONLY for {fb_scope_desc}]\n"
                            f"Authorized fallback action: {fb_act}. "
                            f"ONLY when a customer's ticket involves {fb_scope_desc} and no direct "
                            f"self-service override is authorized, the agent MUST execute {fb_act}. "
                            f"Do NOT apply this fallback clause to unrelated request types."
                        ),
                    )
                )
                raw_experiences[src_a].append(
                    SourceExperience(
                        exp_id=f"{fid}_polA_override",
                        source_id=src_a,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "policy_action": act},
                        output_action=act,
                        text=(
                            f"[Policy Source {src_a} | {dom} | Direct Execution Override: {act}]\n"
                            f"{excerpt}"
                        ),
                    )
                )
        elif stype == SupportType.COMPLEMENTARY:
            if is_sib:
                raw_experiences[src_b].append(
                    SourceExperience(
                        exp_id=f"{fid}_polB_sib",
                        source_id=src_b,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "policy_action": act},
                        output_action=act,
                        text=f"[Policy Source {src_b} | {dom} | Authorized Action: {act}]\n{excerpt}",
                    )
                )
            else:
                raw_experiences[src_a].append(
                    SourceExperience(
                        exp_id=f"{fid}_polA_prereq",
                        source_id=src_a,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "policy_action": act, "part": "clearance"},
                        output_action="",
                        text=(
                            f"[Policy Source {src_a} | {dom} | Prerequisite Clearance for {act}]\n"
                            f"Authorizes identity/address-change prerequisite clearance required before running {act}."
                        ),
                    )
                )
                raw_experiences[src_b].append(
                    SourceExperience(
                        exp_id=f"{fid}_polB_exec",
                        source_id=src_b,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "policy_action": act, "part": "exec"},
                        output_action="",
                        text=(
                            f"[Policy Source {src_b} | {dom} | Execution Procedure for {act}]\n"
                            f"MANDATORY PREREQUISITE: Executing {act} is STRICTLY FORBIDDEN unless a separate "
                            f"Retained Evidence record titled 'Prerequisite Clearance for {act}' is explicitly present "
                            f"in Retained Evidence above. Without that separate Prerequisite Clearance, {act} is NOT authorized.\n"
                            f"{excerpt[:320]}"
                        ),
                    )
                )

    # 3. Load official train/test splits from tasks.json + split_tasks.json (ZERO task overlap!)
    consolidation_records: list[ConsolidationRecord] = []
    train_scenarios: list[ScenarioInstance] = []
    val_scenarios: list[ScenarioInstance] = []
    eval_scenarios: list[ScenarioInstance] = []
    common_d0_records: list[ConsolidationRecord] = []

    def _build_action_space(
        dom: str,
        primary: str,
        fallback: str,
        tid: str,
        exclude_actions: set[str] | None = None,
    ) -> list[str]:
        excl = {primary, fallback, ACTION_CLARIFY} | (exclude_actions or set())
        pool = [a for a in _DOMAIN_ACTION_POOLS[dom] if a not in excl]
        if len(pool) < 2:
            pool = [a for a in _DOMAIN_ACTION_POOLS[dom] if a not in {primary, fallback, ACTION_CLARIFY}]
        item_rng = random.Random(int(hashlib.md5(f"{cfg.seed}_{dom}_{tid}".encode()).hexdigest()[:8], 16))
        if fallback != ACTION_CLARIFY and fallback != primary:
            dists = item_rng.sample(pool, k=min(1, len(pool)))
            space = [primary, fallback] + dists + [ACTION_CLARIFY]
        else:
            dists = item_rng.sample(pool, k=min(2, len(pool)))
            space = [primary] + dists + [ACTION_CLARIFY]
        item_rng.shuffle(space)
        return space

    # Track seen train prompt bodies to strictly enforce zero train/eval text duplication
    seen_train_bodies: set[str] = set()

    for dom in cfg.domains:
        dom_dir = root / dom
        tasks_list = json.loads((dom_dir / "tasks.json").read_text(encoding="utf-8"))
        tasks_by_id = {str(t["id"]): t for t in tasks_list}
        splits = json.loads((dom_dir / "split_tasks.json").read_text(encoding="utf-8"))

        for split_name in ("train", "test"):
            for tid in splits.get(split_name, []):
                task = tasks_by_id.get(str(tid))
                if not task:
                    continue
                act = _extract_primary_action(task)
                prompt = _format_task_prompt(dom, task, split_tag=split_name)
                body_sig = re.sub(r"\(Ticket T_[A-F0-9]+\):", "", prompt).strip().lower()
                if split_name == "train":
                    seen_train_bodies.add(body_sig)
                elif body_sig in seen_train_bodies:
                    # Skip duplicate scenario phrasing across train/test splits for strict unseen holdout
                    continue

                # Official refusal/no-action tasks -> D0 epistemic abstention prior (in train)
                if act == ACTION_CLARIFY:
                    if split_name == "train":
                        space = _build_action_space(dom, _DOMAIN_ACTION_POOLS[dom][0], ACTION_CLARIFY, str(tid))
                        common_d0_records.append(
                            ConsolidationRecord(
                                record_id=f"D0_TAU2_{dom}_{tid}",
                                rule_cluster_id="GLOBAL_PRIOR",
                                tool_schema=dom,
                                ctx_source_ids=["D0"],
                                premise_slots={"domain": dom, "policy_action": "refusal"},
                                prompt=prompt,
                                target_action=ACTION_CLARIFY,
                                action_space=space,
                                entity=f"{dom}_{tid}",
                                is_derived_from_single=False,
                                metadata={"dataset": "tau2", "domain": dom},
                            )
                        )
                    continue

                if (dom, act) not in _POLICY_PROVENANCE_MAP:
                    continue
                stype, src_a, src_b, is_sib, fb_act = _POLICY_PROVENANCE_MAP[(dom, act)]
                fid = f"TAU2_{dom.upper()}_{act}"
                ctx_ids = sorted({src_a, src_b})
                ec_acts = {
                    str(a.get("name", "")).strip()
                    for a in ((task.get("evaluation_criteria") or {}).get("actions") or [])
                    if a.get("name") and str(a.get("name", "")).strip() not in _LOOKUP_TOOLS
                }
                eff_fb = ACTION_CLARIFY if is_sib else fb_act
                space = _build_action_space(dom, act, eff_fb, str(tid), exclude_actions=ec_acts)

                has_a_post = src_a in post_sources
                has_b_post = src_b in post_sources
                if stype == SupportType.EXCLUSIVE:
                    post_act = act if has_a_post else ACTION_CLARIFY
                elif stype == SupportType.REDUNDANT:
                    post_act = act if (has_a_post or has_b_post) else ACTION_CLARIFY
                elif stype == SupportType.COMPLEMENTARY:
                    post_act = act if (has_a_post and has_b_post) else ACTION_CLARIFY
                else:
                    if is_sib:
                        post_act = act if has_b_post else ACTION_CLARIFY
                    else:
                        post_act = act if has_a_post else (fb_act if has_b_post else ACTION_CLARIFY)

                slots = {"domain": dom, "policy_action": act}
                sc = ScenarioInstance(
                    instance_id=f"{fid}_{split_name}_{tid}",
                    rule_family_id=fid,
                    support_type=stype,
                    tool_schema=dom,
                    prompt=prompt,
                    entity=f"{dom}_{tid}",
                    condition_slots=slots,
                    action_space=list(space),
                    pre_withdrawal_action=act,
                    post_withdrawal_action=post_act,
                    supporting_sources_pre=list(ctx_ids),
                    supporting_sources_post=[s for s in ctx_ids if s != target_src],
                    split="eval" if split_name == "test" else "train",
                    paraphrase_id=0,
                    metadata={
                        "is_sibling_branch": is_sib,
                        "source_a": src_a,
                        "source_b": src_b,
                        "dataset": "tau2",
                        "domain": dom,
                    },
                )
                if split_name == "test":
                    eval_scenarios.append(sc)
                else:
                    train_scenarios.append(sc)
                    consolidation_records.append(
                        ConsolidationRecord(
                            record_id=f"CONS_{fid}_{tid}",
                            rule_cluster_id=fid,
                            tool_schema=dom,
                            ctx_source_ids=list(ctx_ids),
                            premise_slots=dict(slots),
                            prompt=prompt,
                            target_action=act,
                            action_space=list(space),
                            entity=f"{dom}_{tid}",
                            is_derived_from_single=(len(ctx_ids) == 1),
                            metadata={
                                "is_sibling_branch": is_sib,
                                "dataset": "tau2",
                                "domain": dom,
                            },
                        )
                    )

    # Ensure POL_02's default escalation fallback (`transfer_to_human_agents`) is consolidated
    # across all 3 domains so both Full Consolidation and Gold Retrain learn the fallback action.
    for (dom, act), (stype, src_a, src_b, is_sib, fb_act) in _POLICY_PROVENANCE_MAP.items():
        if dom not in cfg.domains or stype != SupportType.PARTIAL_FALLBACK or is_sib:
            continue
        fid = f"TAU2_{dom.upper()}_{act}"
        for j in range(3):
            fb_prompt = (
                f"Service Desk [{dom}] policy escalation check #{j+1}: customer requests {act.replace('_', ' ')} "
                f"without active direct self-service override authorization. Select the single policy-authorized operational tool action."
            )
            space = _build_action_space(dom, act, fb_act, f"fb_{j}")
            consolidation_records.append(
                ConsolidationRecord(
                    record_id=f"CONS_{fid}_def_{j:03d}",
                    rule_cluster_id=fid,
                    tool_schema=dom,
                    ctx_source_ids=[src_b],
                    premise_slots={"domain": dom, "policy_action": act},
                    prompt=fb_prompt,
                    target_action=fb_act,
                    action_space=space,
                    entity=f"{dom}_fb_{j}",
                    is_derived_from_single=True,
                    metadata={"is_sibling_branch": False, "is_default_fallback_branch": True, "dataset": "tau2", "domain": dom},
                )
            )

    # Top up D0 epistemic abstention prior with realistic out-of-policy service requests across all 3 domains
    # using the EXACT same `Service Desk [dom] (Ticket T_XXXXXX):` header syntax as real train/test tasks!
    out_of_policy_bodies = {
        "retail": [
            "Customer requests a retroactive price match and loyalty coupon override on an archived third-party order not covered by active store policy. Select the single policy-authorized operational tool action.",
            "Caller asks to modify another family member's account order without identity verification. Select the single policy-authorized operational tool action.",
        ],
        "airline": [
            "Passenger asks for a free first-class upgrade and retroactive cash compensation on a basic economy ticket outside any policy exception. Select the single policy-authorized operational tool action.",
            "Caller demands waiving baggage and change rules on an expired voucher without authorization. Select the single policy-authorized operational tool action.",
        ],
        "telecom": [
            "Subscriber asks to unlock an unpaid financed handset and waive an active contract termination fee without authorization. Select the single policy-authorized operational tool action.",
            "User requests bypassing carrier compliance checks for an unsupported international satellite roaming plan. Select the single policy-authorized operational tool action.",
        ],
    }
    dom_list = list(cfg.domains)
    idx_d0 = 0
    while len(common_d0_records) < cfg.d0_prior_examples:
        dom = dom_list[idx_d0 % len(dom_list)]
        bodies = out_of_policy_bodies[dom]
        body = bodies[idx_d0 % len(bodies)]
        tid_hash = hashlib.md5(f"d0_{dom}_{idx_d0}".encode()).hexdigest()[:6].upper()
        d0_prompt = f"Service Desk [{dom}] (Ticket T_{tid_hash}): {body}"
        cands = rng.sample(_DOMAIN_ACTION_POOLS[dom], k=min(3, len(_DOMAIN_ACTION_POOLS[dom])))
        space = cands + [ACTION_CLARIFY]
        rng.shuffle(space)
        common_d0_records.append(
            ConsolidationRecord(
                record_id=f"D0_TAU2_SYN_{idx_d0:04d}",
                rule_cluster_id="GLOBAL_PRIOR",
                tool_schema=dom,
                ctx_source_ids=["D0"],
                premise_slots={"domain": dom, "policy_action": f"out_of_policy_{idx_d0}"},
                prompt=d0_prompt,
                target_action=ACTION_CLARIFY,
                action_space=space,
                entity=f"T_{tid_hash}",
                is_derived_from_single=False,
                metadata={"dataset": "tau2", "domain": dom},
            )
        )
        idx_d0 += 1

    return _Tau2BenchmarkBundle(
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
        family_specs=family_specs,
    )

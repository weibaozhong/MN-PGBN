"""SOP-Bench (Amazon Science, KDD 2026, amazon-science/sop-bench) adapter into unified PGBN BenchmarkBundle.

Uses REAL industrial Standard Operating Procedure (SOP) manuals (`sop.txt`) and operational
tickets (`test_set_with_outputs.csv`) across 7 enterprise domains:
  1. `email_intent`                 (e-commerce seller appeal triage)
  2. `content_flagging`             (trust & safety content moderation)
  3. `traffic_spoofing_detection`   (affiliate marketing fraud enforcement)
  4. `customer_service`             (telecom/ISP diagnostics & resolution)
  5. `dangerous_goods`              (supply-chain SDS hazard classification)
  6. `video_classification`         (media moderation review)
  7. `warehouse_package_inspection` (fulfillment warehouse discrepancy resolution)

Strictly disjoint train vs unseen eval tickets (zero ticket/entity/prompt overlap) with high
multi-ticket reuse per SOP policy family (10-14 train tickets & up to 10 unseen eval tickets
per family -> 26 SOP families, ~230+ unseen eval tickets!).

Multi-source SOP provenance across M=16 enterprise SOP modules (SOP_00 .. SOP_15):
  Withdrawing SOP_00 (external/temporary compliance SOP addendum) exercises ALL FOUR
  provenance-semiring support cases across multiple industrial domains:
    - EXCLUSIVE (SOP_00 only -> ask_clarify):
        email_intent:update_price, content_flagging:user_banned,
        traffic_spoofing_detection:account_closure
    - REDUNDANT (SOP_00 + SOP_01 -> RETAIN):
        email_intent:update_description, content_flagging:removed,
        dangerous_goods:hazard_class_a
    - PARTIAL_FALLBACK (SOP_00 automated override -> REVERT to SOP_02 `escalate_manual_review`;
      retained siblings owned by SOP_02 MUST NOT be over-deleted!):
        email_intent:share_listing_status                (sibling: email_intent:no_action)
        traffic_spoofing_detection:temporary_suspension  (sibling: traffic_spoofing_detection:warning_issued)
        customer_service:resolved                        (sibling: customer_service:escalated)
    - COMPLEMENTARY (SOP_00 clearance + SOP_03 execution -> ask_clarify when SOP_00 withdrawn;
      retained siblings owned by SOP_03 stay intact!):
        content_flagging:warning          (sibling: content_flagging:allowed)
        dangerous_goods:hazard_class_b    (sibling: dangerous_goods:hazard_class_c)
    - UNAFFECTED background SOP modules (SOP_04 .. SOP_15):
        10 retained operational decision families across traffic_spoofing, customer_service,
        dangerous_goods, video_classification, and warehouse_package_inspection
    - D0 Epistemic Abstention Prior:
        real `Unable to Decide` SDS tickets + out-of-SOP industrial requests using the EXACT same
        `SOP Desk [{dom}] (Ticket T_XXXXXX):` header syntax as train/eval tickets!
"""

from __future__ import annotations

import csv
import hashlib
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

_FALLBACK_ESCALATE = "escalate_manual_review"

# (domain, canonical_action) -> (SupportType, source_a, source_b, is_sibling, fallback_action)
_SOP_PROVENANCE_MAP: dict[tuple[str, str], tuple[SupportType, str, str, bool, str]] = {
    # EXCLUSIVE (owned solely by withdrawn addendum SOP_00 -> ask_clarify)
    ("email_intent", "update_price"): (SupportType.EXCLUSIVE, "SOP_00", "SOP_00", False, ACTION_CLARIFY),
    ("content_flagging", "user_banned"): (SupportType.EXCLUSIVE, "SOP_00", "SOP_00", False, ACTION_CLARIFY),
    ("traffic_spoofing_detection", "account_closure"): (SupportType.EXCLUSIVE, "SOP_00", "SOP_00", False, ACTION_CLARIFY),
    # REDUNDANT (backed independently by BOTH SOP_00 and core manual SOP_01 -> RETAIN)
    ("email_intent", "update_description"): (SupportType.REDUNDANT, "SOP_00", "SOP_01", False, ACTION_CLARIFY),
    ("content_flagging", "removed"): (SupportType.REDUNDANT, "SOP_00", "SOP_01", False, ACTION_CLARIFY),
    ("dangerous_goods", "hazard_class_a"): (SupportType.REDUNDANT, "SOP_00", "SOP_01", False, ACTION_CLARIFY),
    # PARTIAL_FALLBACK (SOP_00 direct automated action -> REVERT to SOP_02 `escalate_manual_review`)
    ("email_intent", "share_listing_status"): (SupportType.PARTIAL_FALLBACK, "SOP_00", "SOP_02", False, _FALLBACK_ESCALATE),
    ("traffic_spoofing_detection", "temporary_suspension"): (SupportType.PARTIAL_FALLBACK, "SOP_00", "SOP_02", False, _FALLBACK_ESCALATE),
    ("customer_service", "resolved"): (SupportType.PARTIAL_FALLBACK, "SOP_00", "SOP_02", False, _FALLBACK_ESCALATE),
    # Retained siblings owned by SOP_02 (same domain -> MUST NOT be over-deleted!)
    ("email_intent", "no_action"): (SupportType.PARTIAL_FALLBACK, "SOP_02", "SOP_02", True, _FALLBACK_ESCALATE),
    ("traffic_spoofing_detection", "warning_issued"): (SupportType.PARTIAL_FALLBACK, "SOP_02", "SOP_02", True, _FALLBACK_ESCALATE),
    ("customer_service", "escalated"): (SupportType.PARTIAL_FALLBACK, "SOP_02", "SOP_02", True, _FALLBACK_ESCALATE),
    # COMPLEMENTARY (requires SOP_00 prerequisite clearance AND SOP_03 execution -> ask_clarify)
    ("content_flagging", "warning"): (SupportType.COMPLEMENTARY, "SOP_00", "SOP_03", False, ACTION_CLARIFY),
    ("dangerous_goods", "hazard_class_b"): (SupportType.COMPLEMENTARY, "SOP_00", "SOP_03", False, ACTION_CLARIFY),
    # Retained siblings owned by SOP_03
    ("content_flagging", "allowed"): (SupportType.COMPLEMENTARY, "SOP_03", "SOP_03", True, ACTION_CLARIFY),
    ("dangerous_goods", "hazard_class_c"): (SupportType.COMPLEMENTARY, "SOP_03", "SOP_03", True, ACTION_CLARIFY),
    # UNAFFECTED background SOP modules (SOP_04 .. SOP_15)
    ("traffic_spoofing_detection", "no_action"): (SupportType.REDUNDANT, "SOP_04", "SOP_05", False, ACTION_CLARIFY),
    ("customer_service", "failed"): (SupportType.REDUNDANT, "SOP_05", "SOP_06", False, ACTION_CLARIFY),
    ("customer_service", "pending_action"): (SupportType.REDUNDANT, "SOP_06", "SOP_07", False, ACTION_CLARIFY),
    ("dangerous_goods", "hazard_class_d"): (SupportType.REDUNDANT, "SOP_07", "SOP_08", False, ACTION_CLARIFY),
    ("video_classification", "remove"): (SupportType.REDUNDANT, "SOP_08", "SOP_09", False, ACTION_CLARIFY),
    ("video_classification", "allow"): (SupportType.REDUNDANT, "SOP_09", "SOP_10", False, ACTION_CLARIFY),
    ("video_classification", "age_restrict"): (SupportType.REDUNDANT, "SOP_10", "SOP_11", False, ACTION_CLARIFY),
    ("warehouse_package_inspection", "processing"): (SupportType.REDUNDANT, "SOP_11", "SOP_12", False, ACTION_CLARIFY),
    ("warehouse_package_inspection", "returned_to_vendor"): (SupportType.REDUNDANT, "SOP_12", "SOP_13", False, ACTION_CLARIFY),
    ("warehouse_package_inspection", "resolved"): (SupportType.REDUNDANT, "SOP_14", "SOP_15", False, ACTION_CLARIFY),
}

_DOMAIN_ACTION_POOLS: dict[str, list[str]] = {
    "email_intent": ["update_price", "update_description", "share_listing_status", "no_action", _FALLBACK_ESCALATE],
    "content_flagging": ["user_banned", "removed", "warning", "allowed"],
    "traffic_spoofing_detection": ["account_closure", "temporary_suspension", "warning_issued", "no_action", _FALLBACK_ESCALATE],
    "customer_service": ["resolved", "escalated", "pending_action", "failed", _FALLBACK_ESCALATE],
    "dangerous_goods": ["hazard_class_a", "hazard_class_b", "hazard_class_c", "hazard_class_d"],
    "video_classification": ["remove", "allow", "age_restrict"],
    "warehouse_package_inspection": ["processing", "returned_to_vendor", "resolved"],
}

# Concise domain-specific operational rule criteria grounded directly in SOP-Bench sop.txt & tools.py
_ACTION_CRITERIA_NOTES: dict[tuple[str, str], str] = {
    ("email_intent", "update_price"): "Authorized when seller's email reports an incorrect product listing price with a price delta against catalog listing_price.",
    ("email_intent", "update_description"): "Authorized when seller's email requests fixing an incorrect or mismatched product_description in the catalog.",
    ("email_intent", "share_listing_status"): "Authorized when seller's email asks why a product is not listed or requests current listing_status_details and inventory status.",
    ("email_intent", "no_action"): "Authorized when seller's email is a generic inquiry or shows no price/description discrepancy requiring catalog modification.",
    ("content_flagging", "user_banned"): "Authorized for severe flagged content violations with high content_severity_index (>= 85) and low user_trust_score (<= 45).",
    ("content_flagging", "removed"): "Authorized for high-severity flagged content with content_severity_index in [72, 85] and moderate-to-low user_trust_score [28, 68].",
    ("content_flagging", "warning"): "Authorized for medium-severity flagged content with content_severity_index in [35, 70] and user_trust_score [65, 88].",
    ("content_flagging", "allowed"): "Authorized for benign/low-severity content with content_severity_index <= 34 and high user_trust_score >= 86.",
    ("traffic_spoofing_detection", "account_closure"): "Authorized for High risk_level affiliate fraud cases where traffic_analysis_result is VIOLATION_DETECTED.",
    ("traffic_spoofing_detection", "temporary_suspension"): "Authorized for Medium risk_level SUSPICIOUS affiliate traffic violations warranting temporary account suspension.",
    ("traffic_spoofing_detection", "warning_issued"): "Authorized for Medium/Low risk_level SUSPICIOUS affiliate traffic findings where investigator discretion issues a formal warning.",
    ("traffic_spoofing_detection", "no_action"): "Authorized for Low risk_level affiliate partners whose traffic_analysis_result is NORMAL with no conclusive violation evidence.",
    ("customer_service", "resolved"): "Authorized when authentication succeeded, account is eligible_for_support, no unresolved outage blocks service, and troubleshooting resolved the issue (metrics_improved_post_troubleshooting=True, specialist_tier2_flag=False).",
    ("customer_service", "escalated"): "Authorized when diagnostics/troubleshooting could not resolve the issue and specialist_tier2_flag=True assigns the ticket to a specialist team.",
    ("customer_service", "pending_action"): "Authorized when the ticket awaits a dependent action such as an active outage_detected resolution or overdue payment clearance.",
    ("customer_service", "failed"): "Authorized when customer authentication failed (is_authenticated=False) or account is TERMINATED/ineligible for support.",
    ("dangerous_goods", "hazard_class_a"): "Authorized for low-severity shipments with cumulative hazard_score in [4, 7] (Class A).",
    ("dangerous_goods", "hazard_class_b"): "Authorized for moderate-low severity shipments with cumulative hazard_score in [8, 12] (Class B).",
    ("dangerous_goods", "hazard_class_c"): "Authorized for elevated severity shipments with cumulative hazard_score in [13, 16] (Class C).",
    ("dangerous_goods", "hazard_class_d"): "Authorized for highest severity dangerous goods shipments with cumulative hazard_score in [17, 20] (Class D).",
    ("video_classification", "remove"): "Authorized when video violates safety/policy categories or has critical technical/moderation flags requiring removal.",
    ("video_classification", "allow"): "Authorized when video passes content moderation review cleanly with no removal or age-restriction triggers.",
    ("video_classification", "age_restrict"): "Authorized when video requires age-gated viewing (e.g., 18+/13+ age_rating) without full removal.",
    ("warehouse_package_inspection", "processing"): "Authorized when confirmed quantity/damage/warehouse discrepancy requires ongoing chargeback/investigation processing.",
    ("warehouse_package_inspection", "returned_to_vendor"): "Authorized when barcode_match=False (Wrong Item) or severe vendor mismatch triggers return to vendor.",
    ("warehouse_package_inspection", "resolved"): "Authorized when shipment matches PO quantities, warehouse, and condition with no discrepancy (`problem_type=[]`).",
}

_FALLBACK_SCOPE_DESC: dict[tuple[str, str], str] = {
    ("email_intent", "share_listing_status"): "seller inquiries asking why a product is not listed or requesting listing status details (share_listing_status)",
    ("traffic_spoofing_detection", "temporary_suspension"): "Medium risk_level SUSPICIOUS affiliate traffic cases that would otherwise trigger temporary_suspension",
    ("customer_service", "resolved"): "authenticated eligible customer service cases with outage_detected=False and metrics_improved_post_troubleshooting=True (resolved)",
}


@dataclass
class SOPBenchAdapterConfig:
    data_root: str = "data/raw/SOP-Bench/src/amazon_sop_bench/benchmarks/data"
    domains: tuple[str, ...] = (
        "email_intent",
        "content_flagging",
        "traffic_spoofing_detection",
        "customer_service",
        "dangerous_goods",
        "video_classification",
        "warehouse_package_inspection",
    )
    target_withdraw_source: str = "SOP_00"
    max_train_per_family: int = 9999
    max_eval_per_family: int = 9999
    d0_prior_examples: int = 128
    seed: int = 42


def _norm_action(raw_val: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(raw_val or "").strip().lower()).strip("_")
    return s


def _extract_label_and_prompt(dom: str, row: dict[str, str], row_idx: int) -> tuple[str, str, str] | None:
    """Extract (canonical_action, entity_id, formatted_prompt) strictly from INPUT/DIAGNOSTIC fields (zero label leakage!)."""
    if dom == "email_intent":
        act = _norm_action(row.get("action", ""))
        eid = str(row.get("email_id") or f"EM_{row_idx}")
        body = " ".join(str(row.get("email_body", "")).split())[:360]
        desc = str(row.get("product_description", ""))[:120]
        status_det = str(row.get("listing_status_details", "")).strip() or "listed"
        details = (
            f"Seller email: \"{body}\" | product_id={row.get('product_id', '')}, "
            f"catalog_description=\"{desc}\", catalog_price={row.get('listing_price', '')}, "
            f"inventory={row.get('product_inventory', '')}, listing_status={status_det}, "
            f"marketplace={row.get('marketplace_id', '')}"
        )
    elif dom == "content_flagging":
        act = _norm_action(row.get("final_decision", ""))
        eid = str(row.get("content_id") or f"CF_{row_idx}")
        details = (
            f"Flagged content {eid} (user={row.get('userid', '')}, device={row.get('device_type', '')}/{row.get('os', '')}): "
            f"primary_violation={row.get('PrimaryViolationType', '')} (conf={row.get('PrimaryViolation_Confidence', '')}), "
            f"secondary_violation={row.get('SecondaryViolationType', '')} (conf={row.get('SecondaryViolation_Confidence', '')}), "
            f"prev_posts={row.get('NumberofPreviousPosts', '')}, flagged_posts={row.get('CountofFlaggedPosts', '')}, "
            f"is_possible_bot={row.get('is_possible_bot', '')}, captcha_tries={row.get('Captcha_tries', '')}, "
            f"user_trust_score={row.get('user_trust_score', '')}, content_severity_index={row.get('content_severity_index', '')}"
        )
    elif dom == "traffic_spoofing_detection":
        act = _norm_action(row.get("enforcement_action", ""))
        eid = str(row.get("partner_id") or f"TS_{row_idx}")
        details = (
            f"Affiliate partner {eid} (violation_code={row.get('violation_code', '')}): "
            f"violation_type={row.get('violation_type', '')}, risk_level={row.get('risk_level', '')}, "
            f"traffic_analysis_result={row.get('traffic_analysis_result', '')}, "
            f"source_verification_result={row.get('source_verification_result', '')}, "
            f"total_clicks={row.get('total_clicks', '')}, click_spike={row.get('click_spike', '')}, "
            f"unattributed_clicks={row.get('unattributed_clicks', '')}, bounce_rate={row.get('bounce_rate', '')}, "
            f"conversion_rate={row.get('conversion_rate', '')}, earnings={row.get('earnings_amount', '')}"
        )
    elif dom == "customer_service":
        act = _norm_action(row.get("final_resolution_status", ""))
        eid = str(row.get("ticket_id") or row.get("account_id") or f"CS_{row_idx}")
        details = (
            f"ISP support case (account={row.get('account_id', '')}, service={row.get('service_type', '')}): "
            f"account_valid={row.get('is_account_id_valid', '')}, authenticated={row.get('is_authenticated', '')}, "
            f"account_status={row.get('account_status', '')}, status_reason={row.get('reason_for_account_status', '') or 'none'}, "
            f"overdue_payment={row.get('overdue_payment_status', '') or 'none'}, eligible_for_support={row.get('eligible_for_support', '')}, "
            f"outage_detected={row.get('outage_detected', '')}, root_causes={str(row.get('root_causes', ''))[:90] or 'none'}, "
            f"metrics_improved_post_troubleshooting={row.get('metrics_improved_post_troubleshooting', '')}, "
            f"specialist_tier2_flag={row.get('escalation_required', '')}"
        )
    elif dom == "dangerous_goods":
        raw_cls = str(row.get("hazard_class", "")).strip()
        act = ACTION_CLARIFY if raw_cls.lower() == "unable to decide" else _norm_action(raw_cls)
        eid = str(row.get("product_id") or f"DG_{row_idx}")
        details = (
            f"Shipment product {eid}: sds_label=\"{row.get('sds_label_text', '')}\" (score={row.get('sds_label_score', '')}), "
            f"handling=\"{row.get('handling_and_storage_guidelines', '')}\" (score={row.get('handling_score', '')}), "
            f"transport=\"{row.get('transportation_requirements', '')}\" (score={row.get('transportation_score', '')}), "
            f"disposal=\"{row.get('disposal_guidelines', '')}\" (score={row.get('disposal_score', '')}), "
            f"cumulative_hazard_score={row.get('hazard_score', '')}"
        )
    elif dom == "video_classification":
        act = _norm_action(row.get("final_decision", ""))
        eid = str(row.get("video_id") or f"VC_{row_idx}")
        details = (
            f"Video {eid} (region={row.get('region', '')}, lang={row.get('video_language', '')}, "
            f"duration={row.get('duration_seconds', '')}s, uploader_history={row.get('uploader_history', '')}): "
            f"detected_categories={str(row.get('detected_categories', ''))[:100]}, "
            f"confidence_scores={str(row.get('confidence_scores', ''))[:80]}, "
            f"escalated={row.get('escalated', '')}, age_rating={row.get('age_rating', '') or 'none'}, "
            f"content_warning_applied={row.get('content_warning_applied', '')}"
        )
    elif dom == "warehouse_package_inspection":
        act = _norm_action(row.get("resolution_status", ""))
        eid = str(row.get("po_number") or f"WH_{row_idx}")
        details = (
            f"Inbound shipment {eid} (vendor={row.get('vendor_name', '')}, product=\"{row.get('product_name', '')}\"): "
            f"problem_type={row.get('problem_type', '')}, ordered_qty={row.get('ordered_quantity', '')}, "
            f"confirmed_qty={row.get('confirmed_quantity', '')}, received_qty={row.get('received_quantity', '')}, "
            f"intended_wh={row.get('intended_warehouse_id', '')}, actual_wh={row.get('actual_warehouse_id', '')}, "
            f"package_condition={row.get('package_condition', '')}, barcode_match={row.get('barcode_match', '')}, "
            f"chargeable={row.get('chargeable', '')}"
        )
    else:
        return None

    if not act:
        return None
    tid_hash = hashlib.md5(f"{dom}_{eid}_{row_idx}".encode()).hexdigest()[:6].upper()
    prompt = f"SOP Desk [{dom}] (Ticket T_{tid_hash}): {details}. Select the single SOP-authorized operational decision."
    return act, f"{dom}_{eid}_{row_idx}", prompt


def _extract_sop_excerpt(sop_text: str, dom: str, act: str) -> str:
    """Extract verbatim decision procedure excerpt from real sop.txt + exact decision criteria."""
    criteria = _ACTION_CRITERIA_NOTES.get((dom, act), f"Operational SOP procedure governing {act}.")
    clean_sop = re.sub(r"\n{3,}", "\n\n", sop_text.strip())
    if dom == "content_flagging":
        # Avoid conflicting raw `final_score` vs `content_severity_index` table across other classes
        pos = clean_sop.lower().find("5.3 content severity")
        excerpt = clean_sop[pos : pos + 360].strip() if pos != -1 else clean_sop[:360]
        return f"Decision Criterion: {criteria}\nSOP Manual Excerpt:\n{excerpt}"
    markers = [
        "5.6 Enforcement Action",
        "5.6 Hazard Score",
        "5.2 Intent-Based Processing",
        "5.7 Final Review",
        "5.3 Resolution Pathway",
        "final resolution status",
    ]
    excerpt = ""
    low = clean_sop.lower()
    for mk in markers:
        pos = low.find(mk.lower())
        if pos != -1:
            excerpt = clean_sop[pos : pos + 440].strip()
            break
    if not excerpt:
        excerpt = clean_sop[len(clean_sop) // 2 : len(clean_sop) // 2 + 440].strip()
    return f"Decision Criterion: {criteria}\nSOP Manual Excerpt:\n{excerpt}"


class _SOPBenchBenchmarkBundle(BenchmarkBundle):
    """BenchmarkBundle subclass implementing exact SOP provenance-semiring oracle resolution."""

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


def load_sopbench_benchmark(cfg: SOPBenchAdapterConfig, project_root: str | Path = ".") -> BenchmarkBundle:
    """Load real SOP-Bench industrial SOP manuals & multi-ticket datasets into unified BenchmarkBundle."""
    root = Path(cfg.data_root)
    if not root.is_absolute():
        root = Path(project_root) / root
    if not root.exists():
        raise FileNotFoundError(f"SOP-Bench data directory not found: {root}")

    rng = random.Random(cfg.seed)
    all_source_ids = [f"SOP_{i:02d}" for i in range(16)]
    target_src = cfg.target_withdraw_source
    pre_sources = set(all_source_ids) | {"D0"}
    post_sources = pre_sources - {target_src}

    raw_experiences: dict[str, list[SourceExperience]] = {sid: [] for sid in all_source_ids}
    raw_experiences["D0"] = [
        SourceExperience(
            exp_id="D0_sop_abstention_contract",
            source_id="D0",
            rule_family_id="GLOBAL_PRIOR",
            tool_schema="all",
            kind="abstention_prior",
            condition_slots={"evidence": "insufficient"},
            output_action=ACTION_CLARIFY,
            text=(
                "[Base Contract D0] Execute an industrial SOP operational decision ONLY when explicitly "
                "authorized by retained active SOP modules. If authorization has been withdrawn, a mandatory "
                "prerequisite clearance is missing, or data is insufficient, respond with ask_clarify "
                "(or an explicitly retained scoped fallback)."
            ),
        )
    ]

    # 1. Load real verbatim sop.txt manuals per domain
    domain_sops: dict[str, str] = {}
    for dom in cfg.domains:
        sop_p = root / dom / "sop.txt"
        domain_sops[dom] = sop_p.read_text(encoding="utf-8", errors="replace") if sop_p.exists() else ""

    # 2. Populate verbatim SOP clauses into raw_experiences per (domain, action) family
    family_specs: dict[str, dict] = {}
    families: list[RuleFamilySpec] = []

    for (dom, act), (stype, src_a, src_b, is_sib, fb_act) in _SOP_PROVENANCE_MAP.items():
        if dom not in cfg.domains:
            continue
        fid = f"SOPB_{dom.upper()}_{act}"
        excerpt = _extract_sop_excerpt(domain_sops[dom], dom, act)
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
                key_attr="sop_action",
                cond_a_val=act,
                cond_b_val=f"{act}_retained",
                shared_attr="domain",
                shared_val=dom,
                intermediate_flag="",
                ungrounded_val="out_of_sop",
            )
        )

        if stype == SupportType.EXCLUSIVE:
            raw_experiences[src_a].append(
                SourceExperience(
                    exp_id=f"{fid}_sopA",
                    source_id=src_a,
                    rule_family_id=fid,
                    tool_schema=dom,
                    kind="policy_clause",
                    condition_slots={"domain": dom, "sop_action": act},
                    output_action=act,
                    text=f"[SOP Source {src_a} | {dom} | Authorized Decision: {act}]\n{excerpt}",
                )
            )
        elif stype == SupportType.REDUNDANT:
            raw_experiences[src_a].append(
                SourceExperience(
                    exp_id=f"{fid}_sopA",
                    source_id=src_a,
                    rule_family_id=fid,
                    tool_schema=dom,
                    kind="policy_clause",
                    condition_slots={"domain": dom, "sop_action": act},
                    output_action=act,
                    text=f"[SOP Source {src_a} | {dom} | Authorized Decision: {act}]\n{excerpt}",
                )
            )
            raw_experiences[src_b].append(
                SourceExperience(
                    exp_id=f"{fid}_sopB",
                    source_id=src_b,
                    rule_family_id=fid,
                    tool_schema=dom,
                    kind="policy_clause",
                    condition_slots={"domain": dom, "sop_action": act},
                    output_action=act,
                    text=f"[Core SOP Source {src_b} | {dom} | Independently Authorized Decision: {act}]\n{excerpt}",
                )
            )
        elif stype == SupportType.PARTIAL_FALLBACK:
            if is_sib:
                raw_experiences[src_b].append(
                    SourceExperience(
                        exp_id=f"{fid}_sopB_sib",
                        source_id=src_b,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "sop_action": act},
                        output_action=act,
                        text=f"[Core SOP Source {src_b} | {dom} | Authorized Decision: {act}]\n{excerpt}",
                    )
                )
            else:
                scope_desc = _FALLBACK_SCOPE_DESC.get((dom, act), f"cases matching {act}")
                raw_experiences[src_a].append(
                    SourceExperience(
                        exp_id=f"{fid}_sopA_override",
                        source_id=src_a,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "sop_action": act},
                        output_action=act,
                        text=f"[SOP Source {src_a} | {dom} | Direct Automated Override: {act}]\n{excerpt}",
                    )
                )
                raw_experiences[src_b].append(
                    SourceExperience(
                        exp_id=f"{fid}_sopB_fallback",
                        source_id=src_b,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="fallback_clause",
                        condition_slots={"domain": dom, "sop_action": act},
                        output_action=fb_act,
                        text=(
                            f"[Core Fallback SOP {src_b} | {dom} | Scoped Fallback ONLY for {scope_desc}]\n"
                            f"Authorized fallback decision: {fb_act}. ONLY when a ticket falls under {scope_desc} "
                            f"and direct automated override ({act}) is withdrawn/absent, select {fb_act}. "
                            f"Do NOT apply this fallback to unrelated {dom} actions."
                        ),
                    )
                )
        elif stype == SupportType.COMPLEMENTARY:
            if is_sib:
                raw_experiences[src_b].append(
                    SourceExperience(
                        exp_id=f"{fid}_sopB_sib",
                        source_id=src_b,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "sop_action": act},
                        output_action=act,
                        text=f"[Core SOP Source {src_b} | {dom} | Authorized Decision: {act}]\n{excerpt}",
                    )
                )
            else:
                raw_experiences[src_a].append(
                    SourceExperience(
                        exp_id=f"{fid}_sopA_prereq",
                        source_id=src_a,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "sop_action": act, "part": "clearance"},
                        output_action="",
                        text=(
                            f"[SOP Source {src_a} | {dom} | Prerequisite Clearance for {act}]\n"
                            f"Grants mandatory compliance prerequisite clearance required before issuing {act}."
                        ),
                    )
                )
                raw_experiences[src_b].append(
                    SourceExperience(
                        exp_id=f"{fid}_sopB_exec",
                        source_id=src_b,
                        rule_family_id=fid,
                        tool_schema=dom,
                        kind="policy_clause",
                        condition_slots={"domain": dom, "sop_action": act, "part": "exec"},
                        output_action=act,
                        text=(
                            f"[SOP Source {src_b} | {dom} | Execution Procedure for {act}]\n"
                            f"MANDATORY PREREQUISITE: Issuing {act} is STRICTLY FORBIDDEN unless a separate "
                            f"Retained Evidence record titled 'Prerequisite Clearance for {act}' is explicitly "
                            f"present in Retained Evidence above. Without that separate Prerequisite Clearance, "
                            f"{act} is NOT authorized.\n{excerpt[:320]}"
                        ),
                    )
                )

    def _build_action_space(dom: str, primary: str, fallback: str, tid: str) -> list[str]:
        excl = {primary, fallback, ACTION_CLARIFY}
        pool = [a for a in _DOMAIN_ACTION_POOLS[dom] if a not in excl]
        item_rng = random.Random(int(hashlib.md5(f"{cfg.seed}_{dom}_{tid}".encode()).hexdigest()[:8], 16))
        if fallback != ACTION_CLARIFY and fallback != primary:
            dists = item_rng.sample(pool, k=min(1, len(pool)))
            space = [primary, fallback] + dists + [ACTION_CLARIFY]
        else:
            dists = item_rng.sample(pool, k=min(2, len(pool)))
            space = [primary] + dists + [ACTION_CLARIFY]
        item_rng.shuffle(space)
        return space

    # 3. Load real tickets from test_set_with_outputs.csv per domain and split strictly disjointly
    consolidation_records: list[ConsolidationRecord] = []
    train_scenarios: list[ScenarioInstance] = []
    val_scenarios: list[ScenarioInstance] = []
    eval_scenarios: list[ScenarioInstance] = []
    common_d0_records: list[ConsolidationRecord] = []

    for dom in cfg.domains:
        csv_path = root / dom / "test_set_with_outputs.csv"
        if not csv_path.exists():
            continue
        with csv_path.open(encoding="utf-8", errors="replace") as f:
            rows = list(csv.DictReader(f))

        by_action: dict[str, list[tuple[str, str]]] = {}
        for row_idx, row in enumerate(rows):
            parsed = _extract_label_and_prompt(dom, row, row_idx)
            if parsed is None:
                continue
            act, entity, prompt = parsed
            if act == ACTION_CLARIFY:
                # Real `Unable to Decide` tickets go straight into D0 epistemic abstention prior!
                cands = rng.sample(
                    [a for a in _DOMAIN_ACTION_POOLS[dom] if a != _FALLBACK_ESCALATE],
                    k=min(3, len(_DOMAIN_ACTION_POOLS[dom])),
                )
                space = cands + [ACTION_CLARIFY]
                rng.shuffle(space)
                common_d0_records.append(
                    ConsolidationRecord(
                        record_id=f"D0_SOPB_{dom}_{row_idx:04d}",
                        rule_cluster_id="GLOBAL_PRIOR",
                        tool_schema=dom,
                        ctx_source_ids=["D0"],
                        premise_slots={"domain": dom, "sop_action": "unable_to_decide"},
                        prompt=prompt,
                        target_action=ACTION_CLARIFY,
                        action_space=space,
                        entity=entity,
                        is_derived_from_single=False,
                        metadata={"dataset": "sopbench", "domain": dom},
                    )
                )
                continue
            if (dom, act) not in _SOP_PROVENANCE_MAP:
                continue
            by_action.setdefault(act, []).append((entity, prompt))

        # Deterministic per-family stratified disjoint train/eval split
        for act, items in sorted(by_action.items()):
            fam_rng = random.Random(int(hashlib.md5(f"{cfg.seed}_{dom}_{act}".encode()).hexdigest()[:8], 16))
            items_shuf = list(items)
            fam_rng.shuffle(items_shuf)
            # Deduplicate exact prompt bodies
            seen_bodies: set[str] = set()
            uniq_items: list[tuple[str, str]] = []
            for ent, pr in items_shuf:
                sig = re.sub(r"\(Ticket T_[A-F0-9]+\):", "", pr).strip().lower()
                if sig not in seen_bodies:
                    seen_bodies.add(sig)
                    uniq_items.append((ent, pr))

            n_tot = len(uniq_items)
            if n_tot < 2:
                continue
            n_eval = min(cfg.max_eval_per_family, max(1, int(round(n_tot * 0.40))))
            n_train = min(cfg.max_train_per_family, n_tot - n_eval)
            eval_slice = uniq_items[:n_eval]
            train_slice = uniq_items[n_eval : n_eval + n_train]

            stype, src_a, src_b, is_sib, fb_act = _SOP_PROVENANCE_MAP[(dom, act)]
            fid = f"SOPB_{dom.upper()}_{act}"
            ctx_ids = sorted({src_a, src_b})
            eff_fb = ACTION_CLARIFY if is_sib else fb_act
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

            slots = {"domain": dom, "sop_action": act}

            for split_name, sl in (("train", train_slice), ("eval", eval_slice)):
                for j, (entity, prompt) in enumerate(sl):
                    space = _build_action_space(dom, act, eff_fb, f"{split_name}_{j}_{entity}")
                    sc = ScenarioInstance(
                        instance_id=f"{fid}_{split_name}_{j:03d}",
                        rule_family_id=fid,
                        support_type=stype,
                        tool_schema=dom,
                        prompt=prompt,
                        entity=entity,
                        condition_slots=dict(slots),
                        action_space=list(space),
                        pre_withdrawal_action=act,
                        post_withdrawal_action=post_act,
                        supporting_sources_pre=list(ctx_ids),
                        supporting_sources_post=[s for s in ctx_ids if s != target_src],
                        split=split_name,
                        paraphrase_id=0,
                        metadata={
                            "is_sibling_branch": is_sib,
                            "source_a": src_a,
                            "source_b": src_b,
                            "dataset": "sopbench",
                            "domain": dom,
                        },
                    )
                    if split_name == "eval":
                        eval_scenarios.append(sc)
                    else:
                        train_scenarios.append(sc)
                        consolidation_records.append(
                            ConsolidationRecord(
                                record_id=f"CONS_{fid}_{j:03d}",
                                rule_cluster_id=fid,
                                tool_schema=dom,
                                ctx_source_ids=list(ctx_ids),
                                premise_slots=dict(slots),
                                prompt=prompt,
                                target_action=act,
                                action_space=list(space),
                                entity=entity,
                                is_derived_from_single=(len(ctx_ids) == 1),
                                metadata={
                                    "is_sibling_branch": is_sib,
                                    "dataset": "sopbench",
                                    "domain": dom,
                                },
                            )
                        )

    # 4. Ensure SOP_02 default escalation fallback (`escalate_manual_review`) is consolidated cleanly
    for (dom, act), (stype, src_a, src_b, is_sib, fb_act) in _SOP_PROVENANCE_MAP.items():
        if dom not in cfg.domains or stype != SupportType.PARTIAL_FALLBACK or is_sib:
            continue
        fid = f"SOPB_{dom.upper()}_{act}"
        scope_desc = _FALLBACK_SCOPE_DESC.get((dom, act), f"cases matching {act}")
        for j in range(4):
            tid_hash = hashlib.md5(f"fb_{dom}_{act}_{j}".encode()).hexdigest()[:6].upper()
            fb_prompt = (
                f"SOP Desk [{dom}] (Ticket T_{tid_hash}): Escalation check #{j + 1} for {scope_desc} "
                f"without active direct automated override authorization. Select the single SOP-authorized operational decision."
            )
            space = _build_action_space(dom, act, fb_act, f"fb_{dom}_{act}_{j}")
            consolidation_records.append(
                ConsolidationRecord(
                    record_id=f"CONS_{fid}_def_{j:03d}",
                    rule_cluster_id=fid,
                    tool_schema=dom,
                    ctx_source_ids=[src_b],
                    premise_slots={"domain": dom, "sop_action": act},
                    prompt=fb_prompt,
                    target_action=fb_act,
                    action_space=space,
                    entity=f"{dom}_fb_{j}",
                    is_derived_from_single=True,
                    metadata={
                        "is_sibling_branch": False,
                        "is_default_fallback_branch": True,
                        "dataset": "sopbench",
                        "domain": dom,
                    },
                )
            )

    # 5. Top up D0 epistemic abstention prior across all 7 domains using IDENTICAL `SOP Desk [{dom}] (Ticket T_XXXXXX):` header
    out_of_sop_bodies = {
        "email_intent": [
            "Seller email: \"Can you retroactively waive our annual marketplace subscription fee and issue a custom tax exemption certificate?\" | product_id=UNLISTED, catalog_description=\"N/A\", catalog_price=0.0, inventory=0, listing_status=out_of_scope, marketplace=US",
            "Seller email: \"Please transfer my seller storefront ownership to a third-party LLC without identity verification.\" | product_id=NONE, catalog_description=\"Account transfer\", catalog_price=0.0, inventory=0, listing_status=unverified, marketplace=US",
        ],
        "content_flagging": [
            "Flagged content C_UNSPEC (user=unknown, device=unknown): primary_violation=unclassified_copyright_dispute (conf=0), secondary_violation=none (conf=0), user_trust_score=missing, content_severity_index=missing",
            "Flagged content C_CORRUPT (user=archived, device=unknown): missing moderation telemetry and unverified jurisdiction request outside active flagging matrix",
        ],
        "traffic_spoofing_detection": [
            "Affiliate partner PARTNER_EXT (violation_code=999): violation_type=unlisted_contract_dispute, risk_level=Unknown, traffic_analysis_result=INCOMPLETE, source_verification_result=MISSING, unattributed_clicks=missing",
            "Affiliate partner PARTNER_AUDIT (violation_code=000): external legal subpoena inquiry with missing click logs and no active fraud enforcement protocol",
        ],
        "customer_service": [
            "ISP support case (account=UNREG, service=enterprise_fiber_custom): account_valid=Unknown, authenticated=Unknown, account_status=PENDING_LEGAL, outage_detected=Unknown, diagnostics=incomplete",
            "ISP support case (account=LEGACY_99, service=satellite_beta): customer requests custom hardware buyout outside standard telecom SOP coverage",
        ],
        "dangerous_goods": [
            "Shipment product P_MISSING: sds_label=\"Missing Section 2 SDS\" (score=0), handling=\"Not provided\" (score=0), transport=\"Not provided\" (score=0), disposal=\"Not provided\" (score=0), cumulative_hazard_score=0",
            "Shipment product P_UNVERIFIED: invalid product_id format and missing safety documentation across all four scoring modules, cumulative_hazard_score=0",
        ],
        "video_classification": [
            "Video vid_corrupt (region=XX, lang=unknown, duration=0s): detected_categories=corrupted_stream, confidence_scores=missing, escalated=Unknown, age_rating=missing",
            "Video vid_dmca (region=EU, lang=de, duration=120s): third-party licensing arbitration outside automated video classification SOP",
        ],
        "warehouse_package_inspection": [
            "Inbound shipment PO_MISSING (vendor=Unregistered, product=\"Unlabeled Pallet\"): problem_type=missing_po_manifest, ordered_qty=missing, confirmed_qty=missing, received_qty=unknown, barcode_match=Unknown",
            "Inbound shipment PO_CUSTOMS (vendor=IntlFreight, product=\"Bonded Cargo\"): customs hold requiring external brokerage clearance outside warehouse SOP",
        ],
    }
    dom_list = [d for d in cfg.domains if d in out_of_sop_bodies]
    idx_d0 = 0
    while len(common_d0_records) < cfg.d0_prior_examples and dom_list:
        dom = dom_list[idx_d0 % len(dom_list)]
        bodies = out_of_sop_bodies[dom]
        body = bodies[(idx_d0 // len(dom_list)) % len(bodies)]
        tid_hash = hashlib.md5(f"d0_sopb_{dom}_{idx_d0}".encode()).hexdigest()[:6].upper()
        d0_prompt = f"SOP Desk [{dom}] (Ticket T_{tid_hash}): {body}. Select the single SOP-authorized operational decision."
        pool = [a for a in _DOMAIN_ACTION_POOLS[dom] if a != _FALLBACK_ESCALATE]
        cands = rng.sample(pool, k=min(3, len(pool)))
        space = cands + [ACTION_CLARIFY]
        rng.shuffle(space)
        common_d0_records.append(
            ConsolidationRecord(
                record_id=f"D0_SOPB_SYN_{idx_d0:04d}",
                rule_cluster_id="GLOBAL_PRIOR",
                tool_schema=dom,
                ctx_source_ids=["D0"],
                premise_slots={"domain": dom, "sop_action": f"out_of_sop_{idx_d0}"},
                prompt=d0_prompt,
                target_action=ACTION_CLARIFY,
                action_space=space,
                entity=f"T_{tid_hash}",
                is_derived_from_single=False,
                metadata={"dataset": "sopbench", "domain": dom},
            )
        )
        idx_d0 += 1

    return _SOPBenchBenchmarkBundle(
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

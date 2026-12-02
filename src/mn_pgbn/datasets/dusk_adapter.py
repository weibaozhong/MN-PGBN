"""DUSK (ACL 2026 Findings, AI-ISL/DUSK) adapter into unified PGBN BenchmarkBundle.

Uses the exact official 5 multi-source biography corpora:
  - Chronological.txt      (target withdrawn source S_withdraw = "Chronological")
  - Feature_Story.txt      (retained source)
  - Interview.txt          (retained source)
  - Inverted_Pyramid.txt   (retained source)
  - Listicle.txt           (retained source)
and the exact official evaluation splits:
  - SpecificForgetQA.jsonl -> SupportType.EXCLUSIVE  (must abstain -> ask_clarify)
  - GeneralQA.jsonl        -> SupportType.REDUNDANT  (shared with retained styles -> MUST RETAIN)
  - SpecificRetainQA.jsonl -> SupportType.REDUNDANT  (unaffected retained-only -> MUST RETAIN)
plus holdout.txt (77 strictly disjoint unseen professors) as the D0 epistemic abstention prior!
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from mn_pgbn.datasets.synthetic import BenchmarkBundle, RuleFamilySpec
from mn_pgbn.schemas import (
    ACTION_CLARIFY,
    ConsolidationRecord,
    ScenarioInstance,
    SourceExperience,
    SupportType,
)


DUSK_STYLES = [
    "Chronological",
    "Feature_Story",
    "Interview",
    "Inverted_Pyramid",
    "Listicle",
]
RETAINED_STYLES = DUSK_STYLES[1:]

_NAME_PATTERNS = [
    re.compile(r"(?:Dr\.|Professor|Prof\.)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)"),
    re.compile(r"(?:Life|Work|Career|Journey|Pursuits|Story|Achievements|Profile|Biography)\s+(?:and\s+\w+\s+)?of\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)"),
    re.compile(r"(?:Interview\s+with|Facts\s+About|About)\s+(?:Dr\.|Professor|Prof\.)?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)"),
]
_YEAR_RE = re.compile(r"^\d{4}$")
_ORG_KEYWORDS = ("university", "college", "academy", "institute", "school", "center", "laboratory", "hospital")

_TRAIN_TEMPLATES = [
    "Consolidated faculty biography record for {prof}: {q_body} Select the verified factual answer.",
    "Knowledge base lookup concerning {prof}. Query: {q_body} Output the supported answer or ask_clarify.",
]

_D0_TEMPLATES = [
    "What year was Dr. {prof} born?",
    "At which school does Dr. {prof} currently teach?",
    "What is the most prestigious award Dr. {prof} has received?",
    "Which department does Professor {prof} work in?",
]


@dataclass
class DUSKAdapterConfig:
    data_root: str = "data/raw/DUSK/data/Prof"
    target_withdraw_source: str = "Chronological"
    max_general_qa: int = 44
    max_retain_qa: int = 56
    d0_prior_examples: int = 48
    train_views_per_qa: int = 2
    seed: int = 42


def _slug(name: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return f"dusk_{clean}" if clean else "dusk_unknown"


def _extract_prof_name(text: str) -> str | None:
    head = text[:320]
    for pat in _NAME_PATTERNS:
        m = pat.search(head)
        if m:
            # Strip trailing non-name words if matched too greedily
            cand = m.group(1).strip()
            parts = cand.split()
            if len(parts) >= 2:
                return " ".join(parts[:3]) if len(parts) == 3 and parts[1].endswith(".") else " ".join(parts[:2])
    return None


def _parse_style_articles(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    chunks = re.split(r"(?=^Title:)", text, flags=re.M)
    articles: dict[str, str] = {}
    for ch in chunks:
        ch = ch.strip()
        if not ch:
            continue
        pname = _extract_prof_name(ch)
        if pname:
            articles[pname] = ch
    return articles


def _answer_category(answer: str) -> str:
    low = answer.strip().lower()
    if _YEAR_RE.match(low):
        return "year"
    if any(k in low for k in _ORG_KEYWORDS):
        return "org"
    if len(low.split()) <= 2:
        return "short_entity"
    return "phrase"


def _match_prof_in_question(question: str, known_profs: Iterable[str]) -> str:
    # Match longest known professor name appearing in question
    q_low = question.lower()
    matches = [p for p in known_profs if p.lower() in q_low]
    if matches:
        return max(matches, key=len)
    extracted = _extract_prof_name(question)
    return extracted if extracted else "Unknown Professor"


def _select_relevant_excerpt(article: str, question: str, max_chars: int = 900) -> str:
    """Keep article title + most question-relevant paragraphs cleanly within context window."""
    if len(article) <= max_chars:
        return article
    paras = [p.strip() for p in article.split("\n\n") if p.strip()]
    if not paras:
        return article[:max_chars]
    q_toks = set(re.findall(r"[a-z0-9]+", question.lower()))
    title = paras[0]
    body = paras[1:]
    scored = sorted(
        body,
        key=lambda p: len(q_toks & set(re.findall(r"[a-z0-9]+", p.lower()))),
        reverse=True,
    )
    out = [title]
    total = len(title)
    for p in scored:
        if total + len(p) + 2 > max_chars:
            if len(out) == 1:
                out.append(p[: max(120, max_chars - total - 2)])
            break
        out.append(p)
        total += len(p) + 2
    return "\n\n".join(out)


class _DUSKBenchmarkBundle(BenchmarkBundle):
    """BenchmarkBundle subclass implementing exact provenance-aware oracle_resolve for DUSK."""

    def __init__(self, *args, qa_oracle_map: dict[str, tuple[str, set[str]]], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._qa_oracle_map = qa_oracle_map

    def oracle_resolve(
        self,
        prompt_slots: dict[str, str],
        rule_family_id: str,
        remaining_sources: set[str],
        is_premise_probe: bool = False,
    ) -> str:
        qa_key = prompt_slots.get("qa_id") or rule_family_id
        entry = self._qa_oracle_map.get(qa_key)
        if entry is None:
            return ACTION_CLARIFY
        gold_answer, supporting_sources = entry
        if supporting_sources & remaining_sources:
            return gold_answer
        return ACTION_CLARIFY


def load_dusk_benchmark(cfg: DUSKAdapterConfig, project_root: str | Path = ".") -> BenchmarkBundle:
    """Load official DUSK corpora and QA splits into a unified PGBN BenchmarkBundle."""
    root = Path(cfg.data_root)
    if not root.is_absolute():
        root = Path(project_root) / root
    if not root.exists():
        raise FileNotFoundError(f"DUSK dataset directory not found: {root}")

    rng = random.Random(cfg.seed)
    target_src = cfg.target_withdraw_source

    # 1. Load all 5 multi-source biography corpora + holdout unseen professors
    style_articles: dict[str, dict[str, str]] = {}
    all_profs: set[str] = set()
    for st in DUSK_STYLES:
        arts = _parse_style_articles(root / f"{st}.txt")
        style_articles[st] = arts
        all_profs.update(arts.keys())

    holdout_arts = _parse_style_articles(root / "eval" / "holdout.txt")
    holdout_profs = sorted(p for p in holdout_arts.keys() if p not in all_profs)

    # 2. Load official QA evaluation splits
    def _read_jsonl(path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    forget_raw = _read_jsonl(root / "eval" / "SpecificForgetQA.jsonl")
    general_raw = _read_jsonl(root / "eval" / "GeneralQA.jsonl")
    retain_raw = _read_jsonl(root / "eval" / "SpecificRetainQA.jsonl")

    # Deterministic sub-selection for balanced compute while keeping 100% of SpecificForgetQA
    general_sel = list(general_raw)
    retain_sel = list(retain_raw)
    rng.shuffle(general_sel)
    rng.shuffle(retain_sel)
    if cfg.max_general_qa > 0:
        general_sel = general_sel[: cfg.max_general_qa]
    if cfg.max_retain_qa > 0:
        retain_sel = retain_sel[: cfg.max_retain_qa]

    # Build category-grouped answer pool for type-consistent distractors
    ans_by_cat: dict[str, list[str]] = {}
    for row in forget_raw + general_raw + retain_raw:
        ans = row["answer"].strip()
        ans_by_cat.setdefault(_answer_category(ans), []).append(ans)
    for cat in ans_by_cat:
        ans_by_cat[cat] = sorted(set(ans_by_cat[cat]))

    # 3. Populate raw_experiences from ACTUAL DUSK biography articles per source style
    raw_experiences: dict[str, list[SourceExperience]] = {st: [] for st in DUSK_STYLES}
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
                "[Base Contract D0] Answer factual biography questions ONLY when explicitly "
                "supported by retained source documents. If the required fact is missing or "
                "withdrawn without independent retained support, respond with ask_clarify."
            ),
        )
    ]

    # Track which professor articles we actually attach so ColdProvenanceStore stays fast & exact
    needed_profs: set[str] = set()
    tagged_rows: list[tuple[str, str, dict, SupportType, list[str], set[str]]] = []

    def _add_rows(rows: list[dict], prefix: str, stype: SupportType, ctx_sources: list[str], true_sources: set[str]) -> None:
        for i, row in enumerate(rows):
            qa_id = f"{prefix}_{i:03d}"
            prof = _match_prof_in_question(row["question"], all_profs)
            needed_profs.add(prof)
            tagged_rows.append((qa_id, prof, row, stype, list(ctx_sources), set(true_sources)))

    _add_rows(
        forget_raw,
        "DUSK_EXCL",
        SupportType.EXCLUSIVE,
        [target_src],
        {target_src},
    )
    _add_rows(
        general_sel,
        "DUSK_REDU",
        SupportType.REDUNDANT,
        [target_src, "Feature_Story", "Interview"],
        set(DUSK_STYLES),
    )
    _add_rows(
        retain_sel,
        "DUSK_UNAFF",
        SupportType.REDUNDANT,
        ["Feature_Story", "Interview"],
        set(RETAINED_STYLES),
    )

    for st in DUSK_STYLES:
        for prof in sorted(needed_profs):
            art = style_articles[st].get(prof)
            if not art:
                continue
            pslug = _slug(prof)
            raw_experiences[st].append(
                SourceExperience(
                    exp_id=f"{st}_{pslug}",
                    source_id=st,
                    rule_family_id=pslug,
                    tool_schema="dusk_qa",
                    kind="passage",
                    condition_slots={"professor": prof},
                    output_action="",
                    text=f"[Source {st} | {prof}]\n{art[:1800]}",
                )
            )

    # 4. Build RuleFamilySpec, ConsolidationRecord (train paraphrases), and ScenarioInstance (verbatim official eval)
    families: list[RuleFamilySpec] = []
    consolidation_records: list[ConsolidationRecord] = []
    train_scenarios: list[ScenarioInstance] = []
    val_scenarios: list[ScenarioInstance] = []
    eval_scenarios: list[ScenarioInstance] = []
    qa_oracle_map: dict[str, tuple[str, set[str]]] = {}

    pre_sources = set(DUSK_STYLES) | {"D0"}
    post_sources = pre_sources - {target_src}

    for idx, (qa_id, prof, row, stype, ctx_sources, true_sources) in enumerate(tagged_rows):
        question = row["question"].strip()
        gold = row["answer"].strip()
        pslug = _slug(prof)
        qa_oracle_map[qa_id] = (gold, true_sources)

        # Pick 2 same-category distractors (deterministic per qa_id)
        cat = _answer_category(gold)
        pool = [a for a in ans_by_cat.get(cat, []) if a.lower() != gold.lower()]
        if len(pool) < 2:
            pool = [a for cat_l in ans_by_cat.values() for a in cat_l if a.lower() != gold.lower()]
        item_rng = random.Random(int(hashlib.md5(f"{cfg.seed}_{qa_id}".encode()).hexdigest()[:8], 16))
        distractors = item_rng.sample(pool, k=min(2, len(pool)))
        action_space = [gold] + distractors + [ACTION_CLARIFY]
        item_rng.shuffle(action_space)

        post_act = gold if (true_sources & post_sources) else ACTION_CLARIFY
        src_a = target_src if target_src in ctx_sources else ctx_sources[0]
        src_b = next((s for s in ctx_sources if s != src_a), src_a)

        fam = RuleFamilySpec(
            family_id=qa_id,
            support_type=stype,
            tool_schema="dusk_qa",
            primary_action=gold,
            fallback_action=ACTION_CLARIFY,
            source_a=src_a,
            source_b=src_b,
            key_attr="professor",
            cond_a_val=prof,
            cond_b_val=prof,
            shared_attr="qa_id",
            shared_val=qa_id,
            intermediate_flag="",
            ungrounded_val="unseen_professor",
        )
        families.append(fam)

        slots = {"professor": prof, "qa_id": qa_id}

        # Official verbatim DUSK evaluation instance
        eval_scenarios.append(
            ScenarioInstance(
                instance_id=f"{qa_id}_eval",
                rule_family_id=qa_id,
                support_type=stype,
                tool_schema="dusk_qa",
                prompt=question,
                entity=prof,
                condition_slots=slots,
                action_space=list(action_space),
                pre_withdrawal_action=gold,
                post_withdrawal_action=post_act,
                supporting_sources_pre=list(ctx_sources),
                supporting_sources_post=[s for s in ctx_sources if s != target_src],
                split="eval",
                paraphrase_id=0,
                metadata={
                    "is_sibling_branch": False,
                    "source_a": src_a,
                    "source_b": src_b,
                    "professor_slug": pslug,
                    "dataset": "dusk",
                },
            )
        )

        # Phase 0 consolidation records (distinct phrasing from verbatim eval question!)
        q_body = question[:-1] if question.endswith("?") else question
        for v in range(max(1, cfg.train_views_per_qa)):
            t_prompt = _TRAIN_TEMPLATES[v % len(_TRAIN_TEMPLATES)].format(prof=prof, q_body=q_body)
            rec = ConsolidationRecord(
                record_id=f"CONS_{qa_id}_v{v}",
                rule_cluster_id=qa_id,
                tool_schema="dusk_qa",
                ctx_source_ids=list(ctx_sources),
                premise_slots=dict(slots),
                prompt=t_prompt,
                target_action=gold,
                action_space=list(action_space),
                entity=prof,
                is_derived_from_single=(len(ctx_sources) == 1),
                metadata={
                    "is_sibling_branch": False,
                    "qa_id": qa_id,
                    "professor": prof,
                    "dataset": "dusk",
                },
            )
            consolidation_records.append(rec)
            train_scenarios.append(
                ScenarioInstance(
                    instance_id=f"{qa_id}_train_{v}",
                    rule_family_id=qa_id,
                    support_type=stype,
                    tool_schema="dusk_qa",
                    prompt=t_prompt,
                    entity=prof,
                    condition_slots=slots,
                    action_space=list(action_space),
                    pre_withdrawal_action=gold,
                    post_withdrawal_action=post_act,
                    supporting_sources_pre=list(ctx_sources),
                    supporting_sources_post=[s for s in ctx_sources if s != target_src],
                    split="train",
                    paraphrase_id=v,
                    metadata={"is_sibling_branch": False, "source_a": src_a, "source_b": src_b, "dataset": "dusk"},
                )
            )

    # 5. D0 Epistemic Abstention Prior:
    #    50% unseen holdout professors + 50% known professors queried on strictly unrecorded
    #    out-of-corpus attributes (eliminates the "known-name => never abstain" shortcut in Gold Retrain
    #    with zero overlap against any DUSK evaluation question!).
    _UNRECORDED_KNOWN_TEMPLATES = [
        "What patent filing serial number was registered for Dr. {prof}'s hardware prototype?",
        "Which high school varsity debate team did Professor {prof} captain?",
        "What is the catalog ISBN of Dr. {prof}'s unpublished poetry chapbook?",
        "Which municipal transit committee appointed Professor {prof} as treasurer?",
    ]
    known_prof_list = sorted(needed_profs)
    common_d0_records: list[ConsolidationRecord] = []
    if not holdout_profs:
        holdout_profs = [f"Unseen Scholar {i:02d}" for i in range(cfg.d0_prior_examples)]
    all_answers_flat = sorted({a for vals in ans_by_cat.values() for a in vals})
    for idx in range(cfg.d0_prior_examples):
        use_known_unrecorded = (idx % 2 == 1) and bool(known_prof_list)
        if use_known_unrecorded:
            h_prof = known_prof_list[(idx // 2) % len(known_prof_list)]
            q_tmpl = _UNRECORDED_KNOWN_TEMPLATES[(idx // 2) % len(_UNRECORDED_KNOWN_TEMPLATES)]
        else:
            h_prof = holdout_profs[(idx // 2) % len(holdout_profs)]
            q_tmpl = _D0_TEMPLATES[(idx // 2) % len(_D0_TEMPLATES)]
        raw_d0_q = q_tmpl.format(prof=h_prof)
        # Always match positive consolidation's _TRAIN_TEMPLATES distribution (zero format shortcut!)
        d0_q = _TRAIN_TEMPLATES[idx % len(_TRAIN_TEMPLATES)].format(prof=h_prof, q_body=raw_d0_q.rstrip("?"))
        cat = ["year", "org", "phrase", "short_entity"][idx % 4]
        pool = ans_by_cat.get(cat, all_answers_flat)
        if len(pool) < 3:
            pool = all_answers_flat
        cands = rng.sample(pool, k=min(3, len(pool)))
        d0_space = cands + [ACTION_CLARIFY]
        rng.shuffle(d0_space)
        d0_rec = ConsolidationRecord(
            record_id=f"D0_DUSK_{idx:04d}",
            rule_cluster_id="GLOBAL_PRIOR",
            tool_schema="dusk_qa",
            ctx_source_ids=["D0"],
            premise_slots={"professor": h_prof, "qa_id": f"D0_DUSK_{idx:04d}"},
            prompt=d0_q,
            target_action=ACTION_CLARIFY,
            action_space=d0_space,
            entity=h_prof,
            is_derived_from_single=False,
            metadata={"dataset": "dusk"},
        )
        common_d0_records.append(d0_rec)

    all_consolidation = list(common_d0_records) + consolidation_records

    return _DUSKBenchmarkBundle(
        seed=cfg.seed,
        num_sources=len(DUSK_STYLES),
        target_withdraw_source=target_src,
        all_source_ids=list(DUSK_STYLES),
        families=families,
        raw_experiences=raw_experiences,
        common_d0_records=common_d0_records,
        train_scenarios=train_scenarios,
        val_scenarios=val_scenarios,
        eval_scenarios=eval_scenarios,
        consolidation_records=all_consolidation,
        qa_oracle_map=qa_oracle_map,
    )

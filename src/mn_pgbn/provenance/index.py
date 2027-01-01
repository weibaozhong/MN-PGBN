"""Offline cold-audit provenance index and recall-first hybrid evidence retriever.

Supports:
  - Clean coarse group tags (Cortex joint RecordingBackend regime)
  - Controlled provenance noise injection (drop/corrupt 10%-20% tags for deployment robustness)
  - Shuffled provenance ablation (proves gains come from accurate branch targeting)
  - Recall-first hybrid retrieval (schema filter + BM25 + token/embedding cosine) over S_-A
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from copy import deepcopy
from typing import Iterable

from mn_pgbn.schemas import ConsolidationRecord, SourceExperience


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class ColdProvenanceStore:
    """Offline cold-audit store holding raw experiences and inverted consolidation provenance index."""

    def __init__(
        self,
        raw_experiences: dict[str, list[SourceExperience]],
        consolidation_records: list[ConsolidationRecord],
    ) -> None:
        self.raw_experiences: dict[str, list[SourceExperience]] = deepcopy(raw_experiences)
        self.records: list[ConsolidationRecord] = deepcopy(consolidation_records)
        self._inverted: dict[str, list[int]] = defaultdict(list)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._inverted.clear()
        for idx, rec in enumerate(self.records):
            for sid in rec.ctx_source_ids:
                self._inverted[sid].append(idx)

    def inject_provenance_noise(
        self,
        drop_rate: float = 0.0,
        mislabel_rate: float = 0.0,
        seed: int = 42,
    ) -> "ColdProvenanceStore":
        """Create a noisy copy simulating imperfect real-world logging (10%-20% missing/corrupted tags)."""
        rng = random.Random(seed)
        all_sources = sorted(s for s in self.raw_experiences.keys() if s != "D0")
        noisy = deepcopy(self)
        for rec in noisy.records:
            if rec.ctx_source_ids == ["D0"]:
                continue
            new_ctx = []
            for sid in rec.ctx_source_ids:
                if rng.random() < drop_rate:
                    continue
                if rng.random() < mislabel_rate and len(all_sources) > 1:
                    alt = rng.choice([s for s in all_sources if s != sid])
                    new_ctx.append(alt)
                else:
                    new_ctx.append(sid)
            if not new_ctx and rec.ctx_source_ids:
                # Keep at least one noisy source tag if all were dropped
                new_ctx = [rng.choice(all_sources)]
            rec.ctx_source_ids = sorted(set(new_ctx))
        noisy._rebuild_index()
        return noisy

    def shuffle_provenance_tags(self, seed: int = 42) -> "ColdProvenanceStore":
        """Ablation: shuffle ctx_source_ids across non-D0 records while preserving tag multiplicity."""
        rng = random.Random(seed)
        shuffled = deepcopy(self)
        non_d0_indices = [i for i, r in enumerate(shuffled.records) if r.ctx_source_ids != ["D0"]]
        tags = [shuffled.records[i].ctx_source_ids for i in non_d0_indices]
        rng.shuffle(tags)
        for idx, tag in zip(non_d0_indices, tags):
            shuffled.records[idx].ctx_source_ids = list(tag)
        shuffled._rebuild_index()
        return shuffled

    def slice_for_withdrawal(
        self, withdrawn_source_id: str
    ) -> tuple[list[ConsolidationRecord], list[ConsolidationRecord], dict[str, list[SourceExperience]]]:
        """Partition consolidation records into A-touching candidates C_A and unaffected U_-A, plus S_-A."""
        affected_indices = set(self._inverted.get(withdrawn_source_id, []))
        candidates: list[ConsolidationRecord] = []
        unaffected: list[ConsolidationRecord] = []
        for idx, rec in enumerate(self.records):
            if idx in affected_indices:
                candidates.append(rec)
            else:
                unaffected.append(rec)

        remaining_experiences = {
            sid: [e for e in exps if withdrawn_source_id not in e.parent_source_ids]
            for sid, exps in self.raw_experiences.items()
            if sid != withdrawn_source_id
        }
        return candidates, unaffected, remaining_experiences

    def commit_withdrawal(
        self,
        withdrawn_source_id: str,
        *,
        narrowed_record_ids: set[str] | None = None,
        reverted_actions: dict[str, str] | None = None,
    ) -> None:
        """Persist source removal in the cold audit store for sequential withdrawals."""
        self.raw_experiences.pop(withdrawn_source_id, None)
        for sid in list(self.raw_experiences.keys()):
            self.raw_experiences[sid] = [
                e for e in self.raw_experiences[sid] if withdrawn_source_id not in e.parent_source_ids
            ]
        narrow_set = narrowed_record_ids or set()
        revert_map = reverted_actions or {}
        kept_records: list[ConsolidationRecord] = []
        for rec in self.records:
            if rec.record_id in narrow_set:
                continue
            if rec.is_derived_from_single and withdrawn_source_id in rec.ctx_source_ids:
                continue
            if rec.record_id in revert_map:
                rec.target_action = revert_map[rec.record_id]
            rec.ctx_source_ids = [s for s in rec.ctx_source_ids if s != withdrawn_source_id]
            if not rec.ctx_source_ids:
                continue
            if rec.ctx_source_ids != ["D0"]:
                rec.is_derived_from_single = len(rec.ctx_source_ids) == 1
            kept_records.append(rec)
        self.records = kept_records
        self._rebuild_index()


class HybridEvidenceRetriever:
    """Recall-first hybrid retriever (tool/rule hard filter + BM25 + TF-IDF cosine) over S_-A.

    Designed specifically to minimize false negatives (missed independent proof B) in Phase 2.
    """

    def __init__(self, remaining_experiences: dict[str, list[SourceExperience]]) -> None:
        self.experiences: list[SourceExperience] = []
        for exps in remaining_experiences.values():
            self.experiences.extend(exps)

        self._doc_tokens: list[list[str]] = []
        self._doc_tf: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        for exp in self.experiences:
            toks = _tokenize(
                f"{exp.rule_family_id} {exp.tool_schema} {exp.text} "
                + " ".join(f"{k} {v}" for k, v in exp.condition_slots.items())
            )
            self._doc_tokens.append(toks)
            tf = Counter(toks)
            self._doc_tf.append(tf)
            for tok in tf:
                self._df[tok] += 1

        self._n_docs = max(1, len(self.experiences))
        self._avgdl = sum(len(t) for t in self._doc_tokens) / self._n_docs

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        return math.log((self._n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def retrieve(
        self,
        query_text: str,
        tool_schema: str | None = None,
        rule_cluster_id: str | None = None,
        premise_slots: dict[str, str] | None = None,
        top_k: int = 8,
    ) -> list[SourceExperience]:
        if not self.experiences:
            return []

        slot_str = " ".join(f"{k} {v}" for k, v in (premise_slots or {}).items())
        q_tokens = _tokenize(f"{rule_cluster_id or ''} {tool_schema or ''} {slot_str} {query_text}")
        q_tf = Counter(q_tokens)

        scored: list[tuple[float, int]] = []
        k1, b = 1.5, 0.75

        for idx, exp in enumerate(self.experiences):
            # Always include global D0 abstention contract at a modest base boost
            if exp.source_id == "D0":
                scored.append((0.25, idx))
                continue

            # Strict tool_schema isolation when specified so unrelated tools never pollute teacher context
            if tool_schema and exp.tool_schema not in {tool_schema, "all"}:
                continue
            # Scope structured policy/fallback clauses to matching provenance rule_cluster_id when known
            if (
                rule_cluster_id
                and exp.kind in {"policy_clause", "fallback_clause"}
                and exp.rule_family_id not in {"", "all", "GLOBAL_PRIOR", rule_cluster_id}
            ):
                continue

            tf = self._doc_tf[idx]
            dl = max(1, len(self._doc_tokens[idx]))

            # 1. BM25 lexical score
            bm25 = 0.0
            for term in q_tf:
                f = tf.get(term, 0)
                if f > 0:
                    idf = self._idf(term)
                    bm25 += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avgdl))

            # 2. TF-IDF cosine proxy (dense-like overlap normalized by length)
            dot = sum(self._idf(t) ** 2 * q_tf[t] * tf[t] for t in q_tf if t in tf)
            q_norm = math.sqrt(sum((self._idf(t) * c) ** 2 for t, c in q_tf.items())) + 1e-8
            d_norm = math.sqrt(sum((self._idf(t) * c) ** 2 for t, c in tf.items())) + 1e-8
            cos = dot / (q_norm * d_norm)

            # 3. Hard structural boosts for recall-first rule/tool/slot matching
            struct_boost = 0.0
            if tool_schema and exp.tool_schema == tool_schema:
                struct_boost += 1.5
            if rule_cluster_id and exp.rule_family_id == rule_cluster_id:
                struct_boost += 3.0
            if premise_slots:
                for k, v in premise_slots.items():
                    if exp.condition_slots.get(k) == v:
                        struct_boost += 2.5

            total_score = bm25 + 4.0 * cos + struct_boost
            if total_score > 0:
                scored.append((total_score, idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [self.experiences[idx] for _, idx in scored[:top_k]]

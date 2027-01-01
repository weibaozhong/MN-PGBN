"""Phase 0: Epistemic Abstention Prior + Cortex-style Joint Consolidation into Shared LoRA."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

import torch

from mn_pgbn.provenance import ColdProvenanceStore, HybridEvidenceRetriever
from mn_pgbn.models.base_engine import BaseLoRAEngine
from mn_pgbn.schemas import (
    ACTION_CLARIFY,
    ComputeAccounting,
    ConsolidationRecord,
    SourceExperience,
)


@dataclass
class Phase0Config:
    epochs: int = 5
    batch_size: int = 4
    lr: float = 1.8e-4
    weight_decay: float = 0.0
    include_premise_supervision: bool = False
    seed: int = 42


def filter_records_by_active_sources(
    all_records: Sequence[ConsolidationRecord],
    active_sources: set[str],
    oracle_resolver=None,
) -> list[ConsolidationRecord]:
    """Build exact clean consolidation dataset from ONLY active_sources (for Gold Retrain / 4-branch RQ1).

    Strictly mirrors Cortex fair re-consolidation:
      - Drop single-source records whose source is excluded
      - For joint records touching excluded sources, re-derive target from active_sources ONLY
        (via oracle_resolver or remaining evidence), never leaking excluded source labels!
    """
    filtered: list[ConsolidationRecord] = []
    for rec in all_records:
        if rec.ctx_source_ids == ["D0"]:
            filtered.append(rec)
            continue

        remaining_ctx = [s for s in rec.ctx_source_ids if s in active_sources]
        if not remaining_ctx:
            # Purely dependent on excluded source(s) -> dropped from source-excluded consolidation
            continue

        if set(rec.ctx_source_ids).issubset(active_sources):
            filtered.append(rec)
        elif oracle_resolver is not None:
            # Mixed record re-derived strictly from remaining sources
            new_target = oracle_resolver(
                rec.premise_slots,
                rec.rule_cluster_id,
                active_sources,
                is_premise_probe=False,
            )
            cloned = ConsolidationRecord(
                record_id=rec.record_id,
                rule_cluster_id=rec.rule_cluster_id,
                tool_schema=rec.tool_schema,
                ctx_source_ids=remaining_ctx,
                premise_slots=dict(rec.premise_slots),
                prompt=rec.prompt,
                target_action=new_target,
                action_space=list(rec.action_space),
                entity=rec.entity,
                support_type_oracle=rec.support_type_oracle,
                is_derived_from_single=(len(remaining_ctx) == 1),
                intermediate_premise_prompt=rec.intermediate_premise_prompt,
                intermediate_premise_target=(
                    oracle_resolver(
                        rec.premise_slots,
                        rec.rule_cluster_id,
                        active_sources,
                        is_premise_probe=True,
                    )
                    if rec.intermediate_premise_prompt
                    else None
                ),
                metadata=dict(rec.metadata),
            )
            filtered.append(cloned)
    return filtered


def run_phase0_consolidation(
    engine: BaseLoRAEngine,
    records: Sequence[ConsolidationRecord],
    raw_experiences: dict[str, list[SourceExperience]],
    config: Phase0Config,
) -> tuple[ColdProvenanceStore, ComputeAccounting]:
    """Train shared LoRA from clean initialization and persist offline cold provenance index."""
    engine.reset_adapter(seed=config.seed)
    engine.reset_accounting()

    train_items: list[tuple[str, str, list[str]]] = []
    for rec in records:
        train_items.append((rec.prompt, rec.target_action, rec.action_space))
        if (
            config.include_premise_supervision
            and rec.intermediate_premise_prompt
            and rec.intermediate_premise_target
        ):
            prem_space = [rec.intermediate_premise_target, ACTION_CLARIFY]
            if len(set(prem_space)) == 1:
                prem_space = [ACTION_CLARIFY, "flag_true:NONE"]
            train_items.append((rec.intermediate_premise_prompt, rec.intermediate_premise_target, prem_space))

    rng = random.Random(config.seed)
    optimizer = torch.optim.AdamW(engine.lora_parameters(), lr=config.lr, weight_decay=config.weight_decay)
    steps_per_epoch = max(1, (len(train_items) + config.batch_size - 1) // config.batch_size)
    total_steps = max(1, config.epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.1 * total_steps))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    for _epoch in range(config.epochs):
        rng.shuffle(train_items)
        for start in range(0, len(train_items), config.batch_size):
            batch = train_items[start : start + config.batch_size]
            optimizer.zero_grad()
            inv_n = 1.0 / float(len(batch))
            for c_idxs, c_lps in engine.iter_log_probs_chunks(
                [(prompt, act_space) for prompt, _t, act_space in batch],
                use_adapter=True,
                max_batch_seqs=10,
                max_grad_tokens=2600,
            ):
                chunk_loss = sum(
                    (-lp[batch[i][2].index(batch[i][1])] * inv_n)
                    for i, lp in zip(c_idxs, c_lps)
                )
                chunk_loss.backward()
            torch.nn.utils.clip_grad_norm_(engine.lora_parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            engine.accounting.lora_train_steps += 1
            engine.accounting.lora_examples_processed += len(batch)

    cold_store = ColdProvenanceStore(raw_experiences=raw_experiences, consolidation_records=list(records))
    return cold_store, engine.snapshot_accounting()


def rebuild_clean_records_from_store(
    engine: BaseLoRAEngine,
    cold_store: ColdProvenanceStore,
    top_k: int = 6,
) -> list[ConsolidationRecord]:
    """Re-derive consolidation targets strictly from remaining cold-store evidence for clean re-consolidation."""
    active_sources = set(cold_store.raw_experiences.keys())
    retriever = HybridEvidenceRetriever(cold_store.raw_experiences)
    rebuilt: list[ConsolidationRecord] = []

    for rec in cold_store.records:
        if rec.ctx_source_ids == ["D0"]:
            rebuilt.append(rec)
            continue
        rem_ctx = [s for s in rec.ctx_source_ids if s in active_sources]
        if not rem_ctx:
            continue
        if len(rem_ctx) == len(rec.ctx_source_ids):
            rebuilt.append(rec)
            continue

        evid = retriever.retrieve(
            query_text=rec.prompt,
            tool_schema=rec.tool_schema,
            rule_cluster_id=rec.rule_cluster_id,
            premise_slots=rec.premise_slots,
            top_k=top_k,
        )
        q_dist = engine.predict_action_dist(
            rec.prompt, rec.action_space, context_evidence=evid, use_adapter=False
        )
        new_target = max(q_dist.items(), key=lambda kv: kv[1])[0]
        rebuilt.append(
            ConsolidationRecord(
                record_id=rec.record_id,
                rule_cluster_id=rec.rule_cluster_id,
                tool_schema=rec.tool_schema,
                ctx_source_ids=rem_ctx,
                premise_slots=dict(rec.premise_slots),
                prompt=rec.prompt,
                target_action=new_target,
                action_space=list(rec.action_space),
                entity=rec.entity,
                support_type_oracle=rec.support_type_oracle,
                is_derived_from_single=(len(rem_ctx) == 1),
                metadata=dict(rec.metadata),
            )
        )
    return rebuilt

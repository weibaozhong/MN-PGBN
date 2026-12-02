"""Unified benchmark loader supporting built-in synthetic rules and 4 open-source benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mn_pgbn.datasets.dusk_adapter import DUSKAdapterConfig, load_dusk_benchmark
from mn_pgbn.datasets.mem2act_adapter import Mem2ActAdapterConfig, load_mem2act_benchmark
from mn_pgbn.datasets.sopbench_adapter import SOPBenchAdapterConfig, load_sopbench_benchmark
from mn_pgbn.datasets.synthetic import BenchmarkBundle, MultiSourceBenchmarkGenerator
from mn_pgbn.datasets.tau2_adapter import Tau2AdapterConfig, load_tau2_benchmark


def load_benchmark_bundle(
    raw_cfg: dict[str, Any],
    *,
    project_root: str | Path = ".",
    force_num_sources: int | None = None,
) -> BenchmarkBundle:
    """Build BenchmarkBundle from YAML config `benchmark.dataset` (synthetic | mem2act | dusk | tau2 | sopbench)."""
    bm_cfg = raw_cfg.get("benchmark", {})
    exp_cfg = raw_cfg.get("experiment", {})
    seed = int(exp_cfg.get("seeds", [42])[0])
    dataset_name = str(bm_cfg.get("dataset", "synthetic")).strip().lower()

    if dataset_name == "dusk":
        cfg = DUSKAdapterConfig(
            data_root=str(bm_cfg.get("data_root", "data/raw/DUSK/data/Prof")),
            target_withdraw_source=str(bm_cfg.get("target_withdraw_source", "Chronological")),
            max_general_qa=int(bm_cfg.get("max_general_qa", 44)),
            max_retain_qa=int(bm_cfg.get("max_retain_qa", 56)),
            d0_prior_examples=int(bm_cfg.get("d0_prior_examples", 48)),
            train_views_per_qa=int(bm_cfg.get("train_views_per_qa", 2)),
            seed=seed,
        )
        return load_dusk_benchmark(cfg, project_root=project_root)

    if dataset_name == "mem2act":
        cfg = Mem2ActAdapterConfig(
            data_root=str(bm_cfg.get("data_root", "data/raw/Mem2ActBench/Mem2ACTBench")),
            num_sources=int(force_num_sources or bm_cfg.get("num_sources", 16)),
            target_withdraw_source=str(bm_cfg.get("target_withdraw_source", "MEM_00")),
            max_exclusive=int(bm_cfg.get("max_exclusive", 16)),
            max_redundant=int(bm_cfg.get("max_redundant", 16)),
            max_complementary=int(bm_cfg.get("max_complementary", 12)),
            max_partial_fallback=int(bm_cfg.get("max_partial_fallback", 10)),
            max_unaffected=int(bm_cfg.get("max_unaffected", 66)),
            d0_prior_examples=int(bm_cfg.get("d0_prior_examples", 48)),
            train_views_per_qa=int(bm_cfg.get("train_views_per_qa", 2)),
            seed=seed,
        )
        return load_mem2act_benchmark(cfg, project_root=project_root)

    if dataset_name in {"tau2", "tau2_bench", "tau2-bench"}:
        domains = tuple(bm_cfg.get("domains", ["retail", "airline", "telecom"]))
        cfg = Tau2AdapterConfig(
            data_root=str(bm_cfg.get("data_root", "data/raw/tau2-bench/data/tau2/domains")),
            domains=domains,
            target_withdraw_source=str(bm_cfg.get("target_withdraw_source", "POL_00")),
            d0_prior_examples=int(bm_cfg.get("d0_prior_examples", 48)),
            seed=seed,
        )
        return load_tau2_benchmark(cfg, project_root=project_root)

    if dataset_name in {"sopbench", "sop_bench", "sop-bench"}:
        domains = tuple(
            bm_cfg.get(
                "domains",
                [
                    "email_intent",
                    "content_flagging",
                    "traffic_spoofing_detection",
                    "customer_service",
                    "dangerous_goods",
                    "video_classification",
                    "warehouse_package_inspection",
                ],
            )
        )
        cfg = SOPBenchAdapterConfig(
            data_root=str(bm_cfg.get("data_root", "data/raw/SOP-Bench/src/amazon_sop_bench/benchmarks/data")),
            domains=domains,
            target_withdraw_source=str(bm_cfg.get("target_withdraw_source", "SOP_00")),
            max_train_per_family=int(bm_cfg.get("max_train_per_family", 14)),
            max_eval_per_family=int(bm_cfg.get("max_eval_per_family", 10)),
            d0_prior_examples=int(bm_cfg.get("d0_prior_examples", 64)),
            seed=seed,
        )
        return load_sopbench_benchmark(cfg, project_root=project_root)

    num_sources = int(force_num_sources or bm_cfg.get("num_sources", 16))
    target_src = str(bm_cfg.get("target_withdraw_source", "S00"))
    gen = MultiSourceBenchmarkGenerator(
        num_families_per_type=int(bm_cfg.get("num_families_per_type", 6)),
        num_sources=num_sources,
        train_per_family=int(bm_cfg.get("train_per_family", 6)),
        val_per_family=int(bm_cfg.get("val_per_family", 4)),
        eval_per_family=int(bm_cfg.get("eval_per_family", 8)),
        d0_prior_examples=int(bm_cfg.get("d0_prior_examples", 48)),
        seed=seed,
    )
    return gen.generate(target_withdraw_source=target_src)

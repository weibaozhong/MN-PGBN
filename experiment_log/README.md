# Comparative Experiment Logs (`MN-PGBN`)

This directory archives the multi-run (`seeds = 42, 101, 202`) evaluation logs for the comparative experiments across all three procedural memory benchmarks (`Mem2ActBench`, `SOP-Bench`, and `tau2-bench`) and all five open-weight LLM backbones.

## File Index

| Log File | Paper Reference | Backbone | Benchmarks × Runs | Competing Methods & Bounds |
| :--- | :---: | :--- | :---: | :--- |
| `qwen35_9b_main_comparison_3seeds.json` | Table 1 | `Qwen/Qwen3.5-9B` | 3 × 3 | `Pre-Withdrawal`, `NPO + Retain`, `RMU`, `SimNPO + Retain`, `ATWU`, `GraphSU`, `CSD`, `PlugMem`, `MN-PGBN`, `Gold Retrain` |
| `glm4_9b_main_comparison_3seeds.json` | Table C.1 | `THUDM/GLM-4-9B-0414` | 3 × 3 | `Pre-Withdrawal`, `NPO + Retain`, `RMU`, `SimNPO + Retain`, `ATWU`, `GraphSU`, `CSD`, `PlugMem`, `MN-PGBN`, `Gold Retrain` |
| `deepseek_r1_8b_main_comparison_3seeds.json` | Table C.2 | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | 3 × 3 | `Pre-Withdrawal`, `NPO + Retain`, `RMU`, `SimNPO + Retain`, `ATWU`, `GraphSU`, `CSD`, `PlugMem`, `MN-PGBN`, `Gold Retrain` |
| `qwen35_4b_main_comparison_3seeds.json` | Table C.3 | `Qwen/Qwen3.5-4B` | 3 × 3 | `Pre-Withdrawal`, `NPO + Retain`, `RMU`, `SimNPO + Retain`, `ATWU`, `GraphSU`, `CSD`, `PlugMem`, `MN-PGBN`, `Gold Retrain` |
| `phi4_mini_main_comparison_3seeds.json` | Table C.4 | `microsoft/Phi-4-mini-instruct` | 3 × 3 | `Pre-Withdrawal`, `NPO + Retain`, `RMU`, `SimNPO + Retain`, `ATWU`, `GraphSU`, `CSD`, `PlugMem`, `MN-PGBN`, `Gold Retrain` |
| `qwen35_9b_fair_supervision_comparison_3seeds.json` | Table 3 & Table D.1 | `Qwen/Qwen3.5-9B` | 3 × 3 | Fair-supervision comparative controls under identical unsharpened counterfactual targets (`CSD`, `CF-Filtered CSD`, `CF-Relabeled CSD`, `CF + Paired KL`, `MN-PGBN`, `Std. / Contracted Gold Retrain`) |

## 3-Benchmark Macro Summary Across Five Backbones (Mean ± SD)

| Backbone | Paper Table | Best Parametric Baseline (Acc / FB / TVD) | External Graph `PlugMem` (Acc / FB / TVD) | `MN-PGBN` (Acc / FB / TVD) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.5-9B` | Table 1 | CSD: 72.6±2.4% / 17.0% / 0.3207 | 76.7±0.2% / 74.1% / 0.2896 | **89.5±0.5%** / **85.8±0.4%** / **0.1728±0.0138** |
| `THUDM/GLM-4-9B-0414` | Table C.1 | ATWU: 71.7±1.3% / 19.4% / 0.2473 | 71.9±1.1% / 70.9% / 0.3228 | **90.7±1.2%** / **83.0±2.1%** / **0.1667±0.0043** |
| `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | Table C.2 | CSD: 70.9±4.7% / 11.8% / 0.3333 | 73.0±1.3% / 49.8% / 0.3192 | **91.0±2.5%** / **85.2±3.8%** / **0.1463±0.0043** |
| `Qwen/Qwen3.5-4B` | Table C.3 | CSD: 72.0±2.6% / 27.6% / 0.3006 | 72.5±0.1% / 72.4% / 0.2960 | **90.1±1.0%** / **84.5±0.0%** / **0.1523±0.0113** |
| `microsoft/Phi-4-mini-instruct` | Table C.4 | CSD: 69.4±2.1% / 12.4% / 0.3528 | 61.6±0.7% / 46.3% / 0.4232 | **87.8±0.9%** / **75.9±1.5%** / **0.1846±0.0192** |

## Log Schema

Each JSON log records:
- `protocol`: Backbone identifier, random seeds (`42, 101, 202`), candidate space size (`4`), shared LoRA hyperparameters (`r=16, alpha=32`), attribution thresholds, and step budgets.
- `macro_3benchmark_summary`: Three-benchmark macro `mean` and `sd` across repeated runs.
- `datasets.<benchmark>.dataset_contract`: Exact source count, withdrawn source ID, consolidation/prior record counts, candidate pool size, evaluation query denominators (`OR / FB / OD`), and zero prompt-overlap verification.
- `datasets.<benchmark>.summary_3seed`: Per-benchmark `mean` and `sd` across the three runs.
- `datasets.<benchmark>.per_seed_runs.seed_<id>`: Per-run evaluation metrics (`overall_contract_acc`, `fallback_revert_acc`, `overall_tvd`, `affected_tvd`, `unaffected_tvd`, `over_retention_rate`, `over_deletion_rate`), four-regime breakdown (`acc_by_regime`, `tvd_by_regime`), per-cluster TVD (`per_cluster_tvd`), compute accounting (`compute`), and validation/optimization diagnostics (`optimization_diagnostics`).

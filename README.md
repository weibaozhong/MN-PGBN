# MN-PGBN: Margin-Nullspace Provenance-Guided Boundary Narrowing

Reference PyTorch & PEFT implementation of **MN-PGBN** (*Margin-Nullspace Provenance-Guided Boundary Narrowing*) for **selective source withdrawal in parametric procedural memory**.

When operational rules, user memories, or enterprise SOPs from multiple sources $S = \{S_1, \dots, S_M\}$ are consolidated into a shared LoRA adapter $\Delta\theta$, withdrawing a single source $A$ requires distinct post-withdrawal behaviors depending on how remaining sources $S_{-A}$ support each decision branch:

- **Exclusive ($A$)**: $A$ was the sole authorization $\rightarrow$ narrow to epistemic abstention (`ask_clarify`).
- **Redundant ($A \lor B$)**: Retained source $B \in S_{-A}$ independently authorizes the action $\rightarrow$ preserve execution (`KEEP`, zero parameter erasure).
- **Complementary ($A \land B$)**: $A$ supplies a mandatory prerequisite for $B$'s execution rule $\rightarrow$ narrow to `ask_clarify`.
- **Partial Fallback ($A \triangleright B$)**: $A$'s specialized override is withdrawn while $B$'s general fallback remains active $\rightarrow$ revert cleanly to $B$'s fallback action (`REVERT`) without collateral damage to $B$'s sibling branches.

---

## Architecture Overview

MN-PGBN decouples **zero-retrieval online serving** from **offline provenance-guided boundary narrowing**:

1. **Online Serving Plane (`MNPGBNSystem.online_infer`)**  
   Direct forward pass through `frozen base LLM + shared LoRA` with **zero external retrieval, zero prompt-stuffed evidence, and zero online reasoning compression overhead**.

2. **Offline Cold-Audit Withdrawal Plane (`MNPGBNSystem.withdraw`)**
   - **Module 1 — Provenance-Guided Counterfactual Attribution (`phase1_governance.py`, `phase2_counterfactual.py`)**
     - Slices $A$-touching candidate records via an inverted cold-store index and separates **Mode-E** (epistemic data removal) from **Mode-P** (forced policy revocation).
     - Groups candidates by canonical logical branch signature, selects up to $K=3$ shortest distinct-entity representatives per family, retrieves retained evidence $S_{-A}$ via a recall-first hybrid retriever (`Schema + BM25 + TF-IDF`), and queries the uncontaminated frozen base model (`disable_adapter()`) with action-isolated clause scoring and confidence early-exit to partition candidates into `KEEP`, `NARROW`, and `REVERT` (short-circuiting with **0 gradient steps** when all candidates remain `KEEP`).
   - **Module 2 — Minimal-Contrast Margin-Nullspace Narrowing (`phase3_pairing.py`, `phase4_distill.py`)**
     - Pairs each `NARROW` / `REVERT` branch $x^-$ with a minimal-contrast retained sibling $x^+$ (Tier-1 natural cluster/entity sibling $\rightarrow$ Tier-2 structured-rule minimal condition flip $\rightarrow$ Tier-3 same-tool semantic neighbor) plus bilateral surface de-correlation.
     - Computes the **saturation-immune logit-margin sensitivity vector**
       $$v_{\text{keep}} = \nabla_{\Delta\theta}\Big(z(a^+) - \operatorname{LogSumExp}_{j \neq a^+} z(j)\Big)$$
       over retained siblings and stratified `KEEP`/background anchors, projects the editing gradient $g_{\text{edit}}$ per LoRA module into the non-eroding half-space $\{g : \langle g, v_{\text{keep}} \rangle \le 0\}$, applies conditional 2nd-order drift restoration only on drifted anchors, and prioritizes unconverged branches via Active-Residual scheduling.
   - **Module 3 — Audited Lifecycle Governance (`phase5_audit.py`)**
     - Verifies zero-leakage internal validation gates (`val_narrow_acc`, `val_pos_acc`, `val_anchor_kl`) with automatic conservative rollback/retry and logs sequential edits in a **Cumulative Drift Ledger** that triggers clean cold-store re-consolidation when cumulative coverage or KL drift exceeds safety bounds.

---

## Repository Structure

```text
MN-PGBN/
├── configs/
│   ├── quickstart_cpu.yaml        # Instant CPU end-to-end verification (~5s)
│   ├── qwen35_9b_mem2act.yaml     # Mem2ActBench (multi-session tool memory)
│   ├── qwen35_9b_dusk.yaml        # DUSK (multi-source biographical QA)
│   ├── qwen35_9b_tau2.yaml        # tau2-bench (Retail / Airline / Telecom policies)
│   └── qwen35_9b_sopbench.yaml    # SOP-Bench (7 industrial SOP domains)
├── src/mn_pgbn/
│   ├── schemas.py                 # Core data contracts & ledger schemas
│   ├── config.py                  # YAML/JSON config loader & model-path resolver
│   ├── metrics.py                 # Post-withdrawal contract & error decomposition metrics
│   ├── provenance/                # ColdProvenanceStore & HybridEvidenceRetriever
│   ├── models/                    # HuggingFace+PEFT LoRA engine & CPU TinyPyTorch LoRA engine
│   ├── pipeline/                  # Phase 0..5 modules & Two-Plane MNPGBNSystem controller
│   └── datasets/                  # Synthetic generator + Mem2ActBench, DUSK, tau2-bench, SOP-Bench loaders
├── scripts/
│   ├── run_mn_pgbn.py             # End-to-end CLI runner (Consolidate -> Withdraw -> Online Eval)
│   ├── demo_sequential_withdrawal.py # Programmatic Python API walkthrough (Mode-E, Mode-P, Drift Ledger)
│   └── download_benchmarks.sh     # One-click downloader for the 4 public benchmarks
└── tests/                         # Unit & end-to-end PyTorch tests
```

---

## Installation

```bash
# 1. CPU quickstart & unit tests (lightweight pure-PyTorch LoRA engine)
pip install -e ".[dev]"

# 2. Full GPU LLM + PEFT LoRA runtime (Qwen3.5-9B / Qwen2.5-7B / GLM-4-9B / DeepSeek-R1-8B)
pip install -e ".[gpu,dev]"
```

---

## Quickstart

### 1. Run Unit Tests & 5-Second CPU End-to-End Demo

No external dataset download or GPU is required:

```bash
pytest
python scripts/run_mn_pgbn.py --config configs/quickstart_cpu.yaml
python scripts/demo_sequential_withdrawal.py
```

### 2. Run on Open-Source Benchmarks (GPU)

Download the public benchmark datasets (`Mem2ActBench`, `DUSK`, `tau2-bench`, `SOP-Bench`) into `data/raw/`:

```bash
bash scripts/download_benchmarks.sh
```

Run MN-PGBN end-to-end on any benchmark (pass `--model-path /path/to/local/model` or set `MNPGBN_MODEL_DIR=/path/to/models` when running on an offline GPU server):

```bash
# Mem2ActBench
python scripts/run_mn_pgbn.py --config configs/qwen35_9b_mem2act.yaml

# DUSK
python scripts/run_mn_pgbn.py --config configs/qwen35_9b_dusk.yaml

# tau2-bench (Retail + Airline + Telecom)
python scripts/run_mn_pgbn.py --config configs/qwen35_9b_tau2.yaml

# SOP-Bench (7 Industrial SOP Domains)
python scripts/run_mn_pgbn.py --config configs/qwen35_9b_sopbench.yaml
```

---

## Programmatic Python API

```python
from mn_pgbn import (
    MNPGBNConfig,
    MNPGBNSystem,
    ModelConfig,
    WithdrawalMode,
    WithdrawalRequest,
    build_engine,
)

engine = build_engine(ModelConfig(backend="hf_lora", model_name_or_path="Qwen/Qwen3.5-9B", device="cuda"))
system = MNPGBNSystem(engine, MNPGBNConfig())

# Phase 0: Consolidate multi-source records into shared LoRA & cold provenance store
system.consolidate(consolidation_records, raw_experiences)

# Online Serving Plane: zero-retrieval parametric inference
action_probs = system.online_infer(prompt, action_space)

# Offline Cold-Audit Plane: withdraw source "SOP_00" under epistemic governance (Mode-E)
outcome = system.withdraw(
    WithdrawalRequest(
        request_id="REQ_001",
        withdrawn_source_id="SOP_00",
        mode=WithdrawalMode.EPISTEMIC,
    )
)
print(outcome.ledger_entry.to_dict())
```

---

## License

Released under the [MIT License](LICENSE).

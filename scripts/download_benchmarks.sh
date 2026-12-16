#!/usr/bin/env bash
# Helper script to clone the 3 public evaluation benchmarks used in the paper into data/raw/
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${REPO_ROOT}/data/raw"
mkdir -p "${RAW_DIR}"

clone_if_missing() {
  local name="$1"
  local url="$2"
  if [ -d "${RAW_DIR}/${name}" ]; then
    echo "[skip] ${RAW_DIR}/${name} already exists."
  else
    echo "[clone] ${name} <- ${url}"
    git clone --depth 1 "${url}" "${RAW_DIR}/${name}"
  fi
}

clone_if_missing "Mem2ActBench" "https://github.com/Cantaloupe-M/Mem2ActBench.git"
clone_if_missing "tau2-bench"   "https://github.com/sierra-research/tau2-bench.git"
clone_if_missing "SOP-Bench"    "https://github.com/amazon-science/sop-bench.git"

echo "All 3 benchmark datasets are ready under ${RAW_DIR}."

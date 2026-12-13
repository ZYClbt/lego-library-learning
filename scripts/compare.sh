#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for model in qwen27 gemma27 symbolic; do
    python -u -m experiments.rq3.compare "$model"
done

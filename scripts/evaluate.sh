#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -u -m experiments.rq1.baselines
for mode in mixed fixed parameterized; do
    python -u -m experiments.rq1.evaluate "$mode"
    python -u -m experiments.rq2.transfer "$mode"
done

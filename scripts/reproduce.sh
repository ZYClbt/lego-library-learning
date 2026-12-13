#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m experiments.audit_data
# A fresh output directory needs the two frozen ablation libraries.
for mode in fixed parameterized; do
    target="${LEGO_RESULTS:-results}/rq1/$mode"
    if [[ ! -f "$target/library.json" ]]; then
        mkdir -p "$target"
        cp "results/rq1/$mode/library.json" "$target/"
    fi
done
bash scripts/train.sh mixed
bash scripts/evaluate.sh
bash scripts/compare.sh
python -m experiments.report
python -m unittest discover -s tests -v

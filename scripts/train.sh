#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p .cache
LEGO_SELECTOR=$(mktemp "$PWD/.cache/selector.XXXXXXXX")
export LEGO_SELECTOR
trap 'rm -f "$LEGO_SELECTOR"' EXIT
g++ -std=c++17 -O3 experiments/rq1/selector.cpp -o "$LEGO_SELECTOR"
python -u -m experiments.rq1.train "${1:-mixed}"

#!/usr/bin/env bash
#SBATCH --job-name=lego-rq1
#SBATCH --partition=h100
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LEGO_SELECTOR="$PWD/.cache/selector-$SLURM_JOB_ID"
g++ -std=c++17 -O3 experiments/rq1/selector.cpp -o "$LEGO_SELECTOR"
python -u -m experiments.rq1.train "${1:-mixed}"

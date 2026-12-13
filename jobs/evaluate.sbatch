#!/usr/bin/env bash
#SBATCH --job-name=lego-score
#SBATCH --partition=h100
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -u -m experiments.rq1.baselines
for mode in mixed fixed parameterized; do
    python -u -m experiments.rq1.evaluate "$mode"
    python -u -m experiments.rq2.transfer "$mode"
done

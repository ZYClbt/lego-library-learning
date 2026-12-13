#!/usr/bin/env bash
#SBATCH --job-name=lego-rq3
#SBATCH --partition=h100
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for model in qwen27 gemma27 symbolic; do
    python -u -m experiments.rq3.compare "$model"
done

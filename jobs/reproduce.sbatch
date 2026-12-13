#!/usr/bin/env bash
#SBATCH --job-name=lego-paper
#SBATCH --partition=h100
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m experiments.audit_data
bash jobs/train.sbatch mixed
bash jobs/evaluate.sbatch
bash jobs/compare.sbatch
python -m experiments.report
python -m unittest discover -s tests -v

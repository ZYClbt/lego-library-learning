#!/bin/bash
#SBATCH --job-name=lego-transfer
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=.cache/lego/benchmark/%x-%j.log
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BRICKNET_SOURCE="$PWD/.cache/upstream/bricknet"
exec python -u experiments/novel_pairs/evaluate_transfer.py

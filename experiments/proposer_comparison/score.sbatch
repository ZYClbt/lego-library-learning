#!/bin/bash
#SBATCH --job-name=lego-proposals
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=.cache/lego/benchmark/%x-%j.log
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 BRICKNET_SOURCE="$PWD/.cache/upstream/bricknet"
if [[ "${1:-free}" == constrained ]]; then
    python -u experiments/proposer_comparison/score.py --model-file constrained
    exec python -u experiments/proposer_comparison/diagnostic.py --model-file constrained
fi
exec python -u experiments/proposer_comparison/score.py

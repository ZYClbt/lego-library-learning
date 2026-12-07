#!/bin/bash
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --output=.cache/lego/benchmark/%x-%j.log
set -eu
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Enforce the Slurm reservation even on nodes without memory cgroup accounting.
ulimit -v 134217728
case "$1" in
    dreamcoder|dreamcoder-local)
        options=()
        if [[ "$1" == dreamcoder-local ]]; then
            options+=(--local-candidates)
        fi
        exec python -u scripts/dreamcoder_frontiers.py .cache/upstream/dreamcoder --seconds 0 \
            --train-graphs data/bricknet/component_subset_large/graphs.npz --output ".cache/lego/benchmark/$1" "${options[@]}"
        ;;
    subdue)
        exec python -u experiments/server_baselines/discover_subdue.py .cache/upstream/subdue/src
        ;;
esac

#!/bin/bash
#SBATCH --job-name=lego-gemma
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=56G
#SBATCH --time=00:30:00
#SBATCH --output=.cache/lego/benchmark/%x-%j.log
set -eu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
case "${1:-free}" in
    free) script=infer.py ;;
    constrained) script=constrained.py ;;
    *) exit 2 ;;
esac
exec /mnt/nfs_project_a/yichao/conda_data/envs/zimage/bin/python -u "experiments/proposer_comparison/$script"

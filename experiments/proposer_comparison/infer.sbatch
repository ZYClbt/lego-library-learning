#!/bin/bash
#SBATCH --job-name=lego-27b
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=.cache/lego/benchmark/%x-%j.log
set -eu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
exec /mnt/nfs_project_a/yichao/conda_data/envs/zimage/bin/python -u experiments/proposer_comparison/infer.py "$1"

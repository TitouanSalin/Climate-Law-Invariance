#!/bin/bash
# One training run on an AMD MI100 (ROCm environment):  sbatch slurm/train_amd.sbatch configs/cesm2w/swd.yaml 0
#SBATCH --job-name=climlaw-train-amd
#SBATCH --partition=amdgpunodes
#SBATCH --account=amdgpus
#SBATCH --gres=gpu:mi100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
export CONDA_ENV="${CONDA_ENV_ROCM:-/w/158/tsalin/envs/climlaw_rocm}"
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
source slurm/env.sh
CONFIG="$1"; SEED="${2:-0}"; shift $(( $# < 2 ? $# : 2 ))
python scripts/train.py --config "$CONFIG" --seed "$SEED" "$@"

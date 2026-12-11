#!/bin/bash
#   sbatch slurm/extract_latents_amd.sbatch configs/diagnostics/cesm2w.yaml --models swd --no-baselines
#SBATCH --job-name=climlaw-latents-amd
#SBATCH --partition=amdgpunodes
#SBATCH --account=amdgpus
#SBATCH --gres=gpu:mi100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
export CONDA_ENV="${CONDA_ENV_ROCM:-/w/158/tsalin/envs/climlaw_rocm}"
source slurm/env.sh
CONFIG="$1"; shift $(( $# < 1 ? $# : 1 ))
python scripts/extract_latents.py --config "$CONFIG" "$@"

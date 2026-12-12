#!/bin/bash
# Latent-physics extraction (all runs + baselines, one pass over the data) on an AMD MI100:
#   sbatch slurm/latent_physics_amd.sbatch configs/diagnostics/cesm2w.yaml
#SBATCH --job-name=climlaw-latphys-amd
#SBATCH --partition=amdgpunodes
#SBATCH --account=amdgpus
#SBATCH --gres=gpu:mi100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
export CONDA_ENV="${CONDA_ENV_ROCM:-/w/158/tsalin/envs/climlaw_rocm}"
source slurm/env.sh
CONFIG="$1"; shift $(( $# < 1 ? $# : 1 ))
python scripts/latent_physics.py extract --config "$CONFIG" "$@"

#!/bin/bash
#   sbatch slurm/extract_latents.sbatch configs/diagnostics/cesm2w.yaml [--models swdn --seeds 0]
#SBATCH --job-name=climlaw-latents
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
CONFIG="$1"; shift $(( $# < 1 ? $# : 1 ))
python scripts/extract_latents.py --config "$CONFIG" "$@"

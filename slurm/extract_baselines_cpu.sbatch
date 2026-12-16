#!/bin/bash
# Raw / physics baselines only (CPU; their flattened patches need more RAM than the model latents):
#   sbatch slurm/extract_baselines_cpu.sbatch configs/diagnostics/cesm2w.yaml
#SBATCH --job-name=climlaw-baselines
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
CONFIG="$1"; shift $(( $# < 1 ? $# : 1 ))
python scripts/extract_latents.py --config "$CONFIG" --device cpu --models "$@"   # empty model list: baselines only

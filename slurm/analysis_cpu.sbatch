#!/bin/bash
# Latent extraction + D1/D2/D3 + figures on a CPU node (enough for Lorenz-96):
#   sbatch slurm/analysis_cpu.sbatch configs/diagnostics/l96.yaml v1
#SBATCH --job-name=climlaw-analysis
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
CONFIG="$1"; TAG="${2:?usage: sbatch slurm/analysis_cpu.sbatch <diagnostics config> <tag>}"; shift 2
python scripts/extract_latents.py --config "$CONFIG" --device cpu "$@"   # extra args: --override ... only
python scripts/run_diagnostics.py --config "$CONFIG" --tag "$TAG" "$@"

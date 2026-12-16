#!/bin/bash
#   sbatch slurm/diagnostics.sbatch configs/diagnostics/cesm2w.yaml v1
#SBATCH --job-name=climlaw-diag
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
CONFIG="$1"; TAG="${2:?usage: sbatch slurm/diagnostics.sbatch <config> <tag>}"; shift 2
python scripts/run_diagnostics.py --config "$CONFIG" --tag "$TAG" "$@"

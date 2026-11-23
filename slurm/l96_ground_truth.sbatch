#!/bin/bash
# SINDy sanity check on single-scale Lorenz-96 with known coefficients:
#   sbatch slurm/l96_ground_truth.sbatch
#SBATCH --job-name=climlaw-l96-truth
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
python scripts/l96_ground_truth.py --out "$CLIMLAW_ROOT/results/l96/ground_truth" "$@"

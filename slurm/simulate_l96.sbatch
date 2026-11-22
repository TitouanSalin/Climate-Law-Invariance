#!/bin/bash
#   sbatch slurm/simulate_l96.sbatch
#SBATCH --job-name=climlaw-l96
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
python scripts/simulate_l96.py --config configs/data/l96.yaml "$@"

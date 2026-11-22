#!/bin/bash
# CESM2 extraction from the Pangeo cloud (network-bound). Submit from the repo root:
#   sbatch slurm/extract_cesm2.sbatch                      # all four stores
#   sbatch slurm/extract_cesm2.sbatch --stores historical  # one store
#SBATCH --job-name=climlaw-extract
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
python scripts/extract_cesm2.py --config configs/data/cesm2_cloud.yaml "$@"

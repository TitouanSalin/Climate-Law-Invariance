#!/bin/bash
#   sbatch slurm/merge.sbatch --experiment l96 --tags v1 sweep_swd ... --out sweep
#SBATCH --job-name=climlaw-merge
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
python scripts/merge_results.py "$@"

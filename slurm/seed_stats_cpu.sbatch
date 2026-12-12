#!/bin/bash
# Seed statistics of a diagnostics tag (light CPU job, e.g. chained after an analysis job):
#   sbatch --dependency=afterok:<analysis job> slurm/seed_stats_cpu.sbatch $CLIMLAW_ROOT/results/cesm2w/v3b
#SBATCH --job-name=climlaw-seedstats
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
RESULTS="${1:?usage: sbatch slurm/seed_stats_cpu.sbatch <results dir> [extra args]}"; shift
python scripts/seed_stats.py --results "$RESULTS" "$@"

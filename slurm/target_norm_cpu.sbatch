#!/bin/bash
# Climate invariance of pr / q_sat(T) on CESM2 (no training):
#   sbatch slurm/target_norm_cpu.sbatch configs/cesm2w/noalign.yaml $CLIMLAW_ROOT/results/cesm2w/target_normalization/v1
#SBATCH --job-name=climlaw-targetnorm
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
python scripts/target_invariance_cesm2.py --config "$1" --out "$2" "${@:3}"

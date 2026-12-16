#!/bin/bash
# One training run on a GPU node:  sbatch slurm/train.sbatch configs/cesm2w/swdn.yaml 0
# (arguments are positional: config, seed, then optional extra flags for scripts/train.py)
#SBATCH --job-name=climlaw-train
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
CONFIG="$1"; SEED="${2:-0}"; shift $(( $# < 2 ? $# : 2 ))
python scripts/train.py --config "$CONFIG" --seed "$SEED" "$@"

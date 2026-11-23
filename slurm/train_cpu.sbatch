#!/bin/bash
# CPU training (enough for Lorenz-96):  sbatch slurm/train_cpu.sbatch configs/l96/sindy.yaml 0
#SBATCH --job-name=climlaw-train-cpu
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
CONFIG="$1"; SEED="${2:-0}"; shift $(( $# < 2 ? $# : 2 ))
python scripts/train.py --config "$CONFIG" --seed "$SEED" --device cpu --override train.num_threads=4 "$@"

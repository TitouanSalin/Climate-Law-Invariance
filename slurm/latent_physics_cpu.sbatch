#!/bin/bash
# Latent-physics analyses A1-A3 on a CPU node (after the extraction):
#   sbatch slurm/latent_physics_cpu.sbatch configs/diagnostics/cesm2w.yaml v1
#SBATCH --job-name=climlaw-latphys-cpu
#SBATCH --partition=cpunodes
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/env.sh
CONFIG="$1"; TAG="${2:?usage: sbatch slurm/latent_physics_cpu.sbatch <diagnostics config> <tag>}"; shift 2
python scripts/latent_physics.py analyse --config "$CONFIG" --tag "$TAG" "$@"

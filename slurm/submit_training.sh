#!/bin/bash
# Print (default) or submit (--submit) the full training grid of one experiment.
#   bash slurm/submit_training.sh cesm2            # dry run: prints the sbatch commands
#   bash slurm/submit_training.sh cesm2 --submit   # submits them
#   bash slurm/submit_training.sh l96 --submit     # Lorenz-96 grid on CPU nodes
set -euo pipefail
EXPERIMENT="${1:-cesm2}"; SUBMIT="${2:-}"
SEEDS=(0 1 2)
if [[ "$EXPERIMENT" == "cesm2" ]]; then
  MODELS=(noalign marginal swd swdn sindy sindy_per_climate random_encoder climax)
  SCRIPT=slurm/train.sbatch
else
  MODELS=(noalign marginal swd swdn sindy sindy_per_climate random_encoder)
  SCRIPT=slurm/train_cpu.sbatch
fi
for model in "${MODELS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    cmd=(sbatch --job-name="${EXPERIMENT}-${model}-s${seed}" "$SCRIPT" "configs/${EXPERIMENT}/${model}.yaml" "$seed")
    if [[ "$SUBMIT" == "--submit" ]]; then "${cmd[@]}"; else echo "${cmd[*]}"; fi
  done
done

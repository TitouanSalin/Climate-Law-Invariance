#!/bin/bash
# Print (default) or submit (--submit) the full training grid of one experiment.
#   bash slurm/submit_training.sh cesm2                       # dry run: prints the sbatch commands
#   bash slurm/submit_training.sh cesm2 --submit              # submits them
#   bash slurm/submit_training.sh l96 --submit --after 12345  # start only after job 12345 succeeded
set -euo pipefail
EXPERIMENT="${1:-cesm2}"; shift || true
SUBMIT=""; AFTER=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --submit) SUBMIT=1; shift ;;
    --after) AFTER="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 1 ;;
  esac
done
SEEDS=(0 1 2)
if [[ "$EXPERIMENT" == "cesm2" ]]; then
  MODELS=(noalign marginal swd swdn sindy sindy_per_climate random_encoder climax)
  SCRIPT=slurm/train.sbatch
else
  MODELS=(noalign marginal swd swdn sindy sindy_per_climate random_encoder)
  SCRIPT=slurm/train_cpu.sbatch
fi
DEP=()
[[ -n "$AFTER" ]] && DEP=(--dependency="afterok:${AFTER}")
for model in "${MODELS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    cmd=(sbatch --job-name="${EXPERIMENT}-${model}-s${seed}" "${DEP[@]}" "$SCRIPT" "configs/${EXPERIMENT}/${model}.yaml" "$seed")
    if [[ -n "$SUBMIT" ]]; then "${cmd[@]}"; else echo "${cmd[*]}"; fi
  done
done

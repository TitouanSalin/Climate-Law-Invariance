#!/bin/bash
# Print (default) or submit (--submit) the full training grid of one experiment.
#   bash slurm/submit_training.sh cesm2                       # dry run: prints the sbatch commands
#   bash slurm/submit_training.sh cesm2 --submit              # submits them
#   bash slurm/submit_training.sh l96 --submit --after 12345  # start only after job 12345 succeeded
#   bash slurm/submit_training.sh l96_two --submit --analysis v1  # + CPU analysis (tag v1) after all runs
set -euo pipefail
EXPERIMENT="${1:-cesm2}"; shift || true
SUBMIT=""; AFTER=""; ANALYSIS_TAG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --submit) SUBMIT=1; shift ;;
    --after) AFTER="$2"; shift 2 ;;
    --analysis) ANALYSIS_TAG="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 1 ;;
  esac
done
SEEDS=(0 1 2)
if [[ "$EXPERIMENT" == "cesm2" ]]; then
  MODELS=(noalign marginal swd swdn sindy sindy_per_climate random_encoder climax)
  SCRIPT=slurm/train.sbatch
elif [[ "$EXPERIMENT" == "l96_two" ]]; then
  MODELS=(noalign marginal swd swdn sindy sindy_per_climate sindy_param random_encoder)
  SCRIPT=slurm/train_cpu.sbatch
else
  MODELS=(noalign marginal swd swdn sindy sindy_per_climate random_encoder)
  SCRIPT=slurm/train_cpu.sbatch
fi
DEP=()
[[ -n "$AFTER" ]] && DEP=(--dependency="afterok:${AFTER}")
JOBS=""
for model in "${MODELS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    cmd=(sbatch --parsable --job-name="${EXPERIMENT}-${model}-s${seed}" "${DEP[@]}" "$SCRIPT" "configs/${EXPERIMENT}/${model}.yaml" "$seed")
    if [[ -n "$SUBMIT" ]]; then id=$("${cmd[@]}"); JOBS="${JOBS}:${id%%;*}"; echo "submitted ${id} ${EXPERIMENT}-${model}-s${seed}"
    else echo "${cmd[*]}"; JOBS="${JOBS}:DRYRUN"; fi
  done
done
if [[ -n "$ANALYSIS_TAG" ]]; then
  cmd=(sbatch --parsable --job-name="${EXPERIMENT}-analysis-${ANALYSIS_TAG}" --dependency="afterany${JOBS}"
       slurm/analysis_cpu.sbatch "configs/diagnostics/${EXPERIMENT}.yaml" "$ANALYSIS_TAG")
  if [[ -n "$SUBMIT" ]]; then echo "submitted analysis $("${cmd[@]}")"; else echo "${cmd[*]}"; fi
fi

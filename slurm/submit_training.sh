#!/bin/bash
# Print (default) or submit (--submit) the full training grid of one experiment.
#   bash slurm/submit_training.sh cesm2w                           # dry run: prints the sbatch commands
#   bash slurm/submit_training.sh cesm2w --submit                  # submits them
#   bash slurm/submit_training.sh cesm2w --submit --after 12345    # start only after job 12345 succeeded
#   bash slurm/submit_training.sh l96_two --submit --analysis v1   # + CPU analysis (tag v1) after all runs
#   bash slurm/submit_training.sh cesm2w --submit --analysis v1    # + GPU latent extraction per model, then CPU
#                                                                  #   reference representations + diagnostics
#   add --amd to train and extract on AMD MI100 GPUs (ROCm environment)
set -euo pipefail
EXPERIMENT="${1:-cesm2w}"; shift || true
SUBMIT=""; AFTER=""; ANALYSIS_TAG=""; AMD=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --submit) SUBMIT=1; shift ;;
    --after) AFTER="$2"; shift 2 ;;
    --analysis) ANALYSIS_TAG="$2"; shift 2 ;;
    --amd) AMD=1; shift ;;
    *) echo "unknown argument $1" >&2; exit 1 ;;
  esac
done
SEEDS=(0 1 2)
if [[ "$EXPERIMENT" == "cesm2w" ]]; then
  MODELS=(noalign marginal swd swdn sindy sindy_per_climate sindy_param climax mlp random_encoder)
  SCRIPT=slurm/train.sbatch
elif [[ "$EXPERIMENT" == "l96_two" ]]; then
  MODELS=(noalign marginal swd swdn sindy sindy_per_climate sindy_param random_encoder)
  SCRIPT=slurm/train_cpu.sbatch
else
  MODELS=(noalign marginal swd swdn sindy sindy_per_climate random_encoder)
  SCRIPT=slurm/train_cpu.sbatch
fi
EXTRACT_SCRIPT=slurm/extract_latents.sbatch
if [[ -n "$AMD" ]]; then SCRIPT=slurm/train_amd.sbatch; EXTRACT_SCRIPT=slurm/extract_latents_amd.sbatch; fi
DEP=()
[[ -n "$AFTER" ]] && DEP=(--dependency="afterok:${AFTER}")
JOBS=""
EXTRACT=""
for model in "${MODELS[@]}"; do
  MJOBS=""
  for seed in "${SEEDS[@]}"; do
    cmd=(sbatch --parsable --job-name="${EXPERIMENT}-${model}-s${seed}" "${DEP[@]}" "$SCRIPT" "configs/${EXPERIMENT}/${model}.yaml" "$seed")
    if [[ -n "$SUBMIT" ]]; then id=$("${cmd[@]}"); JOBS="${JOBS}:${id%%;*}"; MJOBS="${MJOBS}:${id%%;*}"; echo "submitted ${id} ${EXPERIMENT}-${model}-s${seed}"
    else echo "${cmd[*]}"; JOBS="${JOBS}:DRYRUN"; MJOBS="${MJOBS}:DRYRUN"; fi
  done
  if [[ -n "$ANALYSIS_TAG" && "$EXPERIMENT" == cesm2* ]]; then  # GPU latent extraction once this model's seeds end
    cmd=(sbatch --parsable --job-name="${EXPERIMENT}-latents-${model}" --dependency="afterany${MJOBS}"
         "$EXTRACT_SCRIPT" "configs/diagnostics/${EXPERIMENT}.yaml" --models "$model" --no-baselines)
    if [[ -n "$SUBMIT" ]]; then id=$("${cmd[@]}"); EXTRACT="${EXTRACT}:${id%%;*}"; echo "submitted ${id} latents ${model}"
    else echo "${cmd[*]}"; EXTRACT="${EXTRACT}:DRYRUN"; fi
  fi
done
[[ -n "$EXTRACT" ]] && JOBS="$EXTRACT"   # CESM2: the CPU analysis waits for the extraction jobs
if [[ -n "$ANALYSIS_TAG" ]]; then
  cmd=(sbatch --parsable --job-name="${EXPERIMENT}-analysis-${ANALYSIS_TAG}" --dependency="afterany${JOBS}"
       slurm/analysis_cpu.sbatch "configs/diagnostics/${EXPERIMENT}.yaml" "$ANALYSIS_TAG")
  if [[ -n "$SUBMIT" ]]; then echo "submitted analysis $("${cmd[@]}")"; else echo "${cmd[*]}"; fi
fi

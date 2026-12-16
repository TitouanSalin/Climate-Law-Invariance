#!/bin/bash
# Alignment-weight sweep of CERA-Marginal on CESM2 (AMD MI100); lambda_align 0 (noalign) and
# 0.45 (marginal) are part of the main grid (submit_training.sh cesm2w), this submits the intermediate weights 1e-4 ... 1e-1:
#   bash slurm/submit_sweep_cesm2w.sh             # dry run (prints the sbatch commands)
#   bash slurm/submit_sweep_cesm2w.sh --submit    # trainings -> latents per model -> D1-D3 (tag sweep_v1)
#                                                 #   + latent-physics extraction (after all trainings) -> A1-A3
set -euo pipefail
SUBMIT=""; TAG="sweep_v1"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --submit) SUBMIT=1; shift ;;
    --tag) TAG="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 1 ;;
  esac
done
MODELS=(marginal_la1e-4 marginal_la1e-3 marginal_la1e-2 marginal_la1e-1)
SEEDS=(0 1 2)
DIAG=configs/diagnostics/cesm2w_sweep.yaml
run() { if [[ -n "$SUBMIT" ]]; then "$@"; else echo "  $*" >&2; echo "DRYRUN"; fi; }
ALL=""; EXTRACT=""
for m in "${MODELS[@]}"; do
  MJ=""
  for s in "${SEEDS[@]}"; do
    id=$(run sbatch --parsable --job-name="cesm2w-${m}-s${s}" slurm/train_amd.sbatch "configs/cesm2w/${m}.yaml" "$s")
    MJ="${MJ}:${id%%;*}"; ALL="${ALL}:${id%%;*}"; echo "train ${m} seed ${s}: ${id}"
  done
  id=$(run sbatch --parsable --job-name="cesm2w-latents-${m}" --dependency="afterany${MJ}" \
       slurm/extract_latents_amd.sbatch "$DIAG" --models "$m" --no-baselines)
  EXTRACT="${EXTRACT}:${id%%;*}"; echo "latents ${m}: ${id}"
done
id=$(run sbatch --parsable --job-name="cesm2w-analysis-${TAG}" --dependency="afterany${EXTRACT}" \
     slurm/analysis_cpu.sbatch "$DIAG" "$TAG")
echo "D1-D3 analysis ${TAG}: ${id}"
lp=$(run sbatch --parsable --job-name="cesm2w-latphys-sweep" --dependency="afterany${ALL}" \
     slurm/latent_physics_amd.sbatch "$DIAG")
echo "latent-physics extraction: ${lp}"
id=$(run sbatch --parsable --job-name="cesm2w-latphys-sweep-cpu" --dependency="afterok:${lp%%;*}" \
     slurm/latent_physics_cpu.sbatch "$DIAG" v1)
echo "latent-physics analyses: ${id}"

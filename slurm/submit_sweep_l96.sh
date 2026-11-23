#!/bin/bash
# Lorenz-96 hyper-parameter sweep (grid defined in src/climlaw/analysis/sweep.py:l96_grid):
#   training (3 seeds per configuration, CPU) -> one analysis job per method family -> merge + figures.
#   bash slurm/submit_sweep_l96.sh            # dry run: prints what would be submitted
#   bash slurm/submit_sweep_l96.sh --submit   # submits everything with Slurm dependencies
#   bash slurm/submit_sweep_l96.sh --submit --analysis-only   # re-run analyses + merge only (runs trained)
set -euo pipefail
SUBMIT=""; ANALYSIS_ONLY=""
for arg in "$@"; do
  case "$arg" in --submit) SUBMIT="--submit" ;; --analysis-only) ANALYSIS_ONLY=1 ;; *) echo "unknown $arg" >&2; exit 1 ;; esac
done
PY="${PYTHON:-/w/20262/tsalin/envs/climlaw/bin/python}"
SEEDS=(0 1 2)
declare -A FAMILY_JOBS FAMILY_MODELS
N_TRAIN=0
sub() {  # submit (or print) an sbatch command; echo the job id
  if [[ "$SUBMIT" == "--submit" ]]; then sbatch --parsable "$@"; else echo "DRYRUN:$RANDOM"; echo "sbatch $*" >&2; fi
}
while IFS='|' read -r family config name overrides; do
  for seed in "${SEEDS[@]}"; do
    [[ -n "$ANALYSIS_ONLY" ]] && continue
    # shellcheck disable=SC2086
    id=$(sub --job-name="l96sw-${name}-s${seed}" slurm/train_cpu.sbatch "$config" "$seed" --override "name=${name}" $overrides)
    FAMILY_JOBS[$family]="${FAMILY_JOBS[$family]:-}:${id##*:}"
  done
  FAMILY_MODELS[$family]="${FAMILY_MODELS[$family]:+${FAMILY_MODELS[$family]},}${name}"
  [[ -z "$ANALYSIS_ONLY" ]] && N_TRAIN=$((N_TRAIN + ${#SEEDS[@]}))
done < <("$PY" -c "
import sys; sys.path.insert(0, 'src')
from climlaw.analysis.sweep import l96_grid
for r in l96_grid(): print(r['family'], r['config'], r['name'], ' '.join(r['overrides']), sep='|')")
TAGS=(v1); ANALYSIS=""
for family in "${!FAMILY_MODELS[@]}"; do
  DEP=(); [[ -n "${FAMILY_JOBS[$family]:-}" ]] && DEP=(--dependency="afterany${FAMILY_JOBS[$family]}")
  id=$(sub --job-name="l96sw-analysis-${family}" "${DEP[@]}" \
       slurm/analysis_cpu.sbatch configs/diagnostics/l96_sweep.yaml "sweep_${family}" \
       --override "models=[${FAMILY_MODELS[$family]}]")
  ANALYSIS="${ANALYSIS}:${id##*:}"; TAGS+=("sweep_${family}")
done
sub --job-name="l96sw-merge" --dependency="afterany${ANALYSIS}" slurm/merge.sbatch \
    --experiment l96 --tags "${TAGS[@]}" --out sweep >/dev/null
echo "Submitted/planned: ${N_TRAIN} training jobs, ${#FAMILY_MODELS[@]} analysis jobs, 1 merge job"

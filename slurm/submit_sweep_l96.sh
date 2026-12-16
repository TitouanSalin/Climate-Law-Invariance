#!/bin/bash
# Lorenz-96 hyper-parameter sweeps (grids in src/climlaw/analysis/sweep.py:GRIDS):
#   training (3 seeds per configuration, CPU) -> one analysis job per family -> merge + figures.
#   bash slurm/submit_sweep_l96.sh --grid sindy_v2                       # dry run (prints the plan)
#   bash slurm/submit_sweep_l96.sh --grid sindy_v2 --submit              # submit with Slurm dependencies
#   bash slurm/submit_sweep_l96.sh --grid sindy_v2 --submit --analysis-only   # analyses + merge only
# Grids: align_sindy_v1 (alignment weights of Fig. 2, merged in results/l96/sweep), sindy_v2 (CERA-SINDy
# reference of Fig. 2, merged in results/l96/sweep2); run them in this order.
set -euo pipefail
SUBMIT=""; ANALYSIS_ONLY=""; GRID="align_sindy_v1"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --submit) SUBMIT="--submit"; shift ;;
    --analysis-only) ANALYSIS_ONLY=1; shift ;;
    --grid) GRID="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 1 ;;
  esac
done
PY="${PYTHON:-python}"
SEEDS=(0 1 2)
declare -A FAMILY_JOBS FAMILY_MODELS
N_TRAIN=0
sub() {  # submit (or print) an sbatch command; echo the job id
  if [[ "$SUBMIT" == "--submit" ]]; then sbatch --parsable "$@"; else echo "DRYRUN:$RANDOM"; echo "sbatch $*" >&2; fi
}
PLAN=$("$PY" -c "
import sys; sys.path.insert(0, 'src')
from climlaw.analysis.sweep import GRIDS
fn, prefix, out, extra, excl = GRIDS['$GRID']
print('META', prefix, out, ' '.join(extra), ' '.join(excl), sep='|')
for r in fn(): print(r['family'], r['config'], r['name'], ' '.join(r['overrides']), sep='|')")
IFS='|' read -r _ PREFIX MERGE_OUT EXTRA_TAGS EXCLUDES <<< "$(head -1 <<< "$PLAN")"
while IFS='|' read -r family config name overrides; do
  for seed in "${SEEDS[@]}"; do
    [[ -n "$ANALYSIS_ONLY" ]] && continue
    # shellcheck disable=SC2086
    id=$(sub --job-name="l96sw-${name}-s${seed}" slurm/train_cpu.sbatch "$config" "$seed" --override "name=${name}" $overrides)
    FAMILY_JOBS[$family]="${FAMILY_JOBS[$family]:-}:${id##*:}"
  done
  FAMILY_MODELS[$family]="${FAMILY_MODELS[$family]:+${FAMILY_MODELS[$family]},}${name}"
  [[ -z "$ANALYSIS_ONLY" ]] && N_TRAIN=$((N_TRAIN + ${#SEEDS[@]}))
done < <(tail -n +2 <<< "$PLAN")
read -r -a TAGS <<< "$EXTRA_TAGS"; ANALYSIS=""
for family in "${!FAMILY_MODELS[@]}"; do
  DEP=(); [[ -n "${FAMILY_JOBS[$family]:-}" ]] && DEP=(--dependency="afterany${FAMILY_JOBS[$family]}")
  id=$(sub --job-name="l96sw-analysis-${family}" "${DEP[@]}" \
       slurm/analysis_cpu.sbatch configs/diagnostics/l96_sweep.yaml "${PREFIX}_${family}" \
       --override "models=[${FAMILY_MODELS[$family]}]")
  ANALYSIS="${ANALYSIS}:${id##*:}"; TAGS+=("${PREFIX}_${family}")
done
EXCL=(); [[ -n "$EXCLUDES" ]] && read -r -a EXCL <<< "$EXCLUDES"
sub --job-name="l96sw-merge-${MERGE_OUT}" --dependency="afterany${ANALYSIS}" slurm/merge.sbatch \
    --experiment l96 --tags "${TAGS[@]}" --out "$MERGE_OUT" ${EXCL[@]:+--exclude "${EXCL[@]}"} >/dev/null
echo "Grid ${GRID}: ${N_TRAIN} training jobs, ${#FAMILY_MODELS[@]} analysis jobs, 1 merge job (-> results/l96/${MERGE_OUT})"

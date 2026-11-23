#!/bin/bash
# Sourced by every sbatch script. Edit the two defaults below once (or export the variables).
# CLIMLAW_ROOT: work directory holding data/, runs/, results/ (~40 GB, see README "Storage").
export CLIMLAW_ROOT="${CLIMLAW_ROOT:-/w/20262/tsalin/climlaw}"
CONDA_SH="${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-/w/20262/tsalin/envs/climlaw}"   # env name or prefix path

if [[ "$CLIMLAW_ROOT" == /path/to/* ]]; then
  echo "ERROR: set CLIMLAW_ROOT in slurm/env.sh (or export it) before submitting jobs." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$CONDA_SH" && conda activate "$CONDA_ENV"
cd "${SLURM_SUBMIT_DIR:-$(pwd)}" || exit 1
mkdir -p logs
echo "[$(date)] host=$(hostname) CLIMLAW_ROOT=$CLIMLAW_ROOT python=$(which python)"
nvidia-smi -L 2>/dev/null || true

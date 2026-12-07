#!/usr/bin/env bash
set -eo pipefail
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
set -u
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/lp-mpl-${SLURM_JOB_ID}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
args=("$1" "$2" "$3")
shift 3
if [[ ${args[0]} == run ]]; then args+=("$SLURM_ARRAY_TASK_ID"); fi
args+=("$@")
exec python -u -m lpspecnet.component_backfill "${args[@]}"

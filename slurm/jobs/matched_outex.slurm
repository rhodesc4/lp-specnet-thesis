#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
set -eo pipefail
[[ $# -eq 4 ]] || { echo 'Use slurm/submit_matched.sh.' >&2; exit 2; }
project_root=$1
study=$2
data_root=$3
resume=$4
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${LP_CONDA_ENV:-texture_cnn}"
set -u
cd "$project_root"
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/lpspecnet-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
mkdir -p "$MPLCONFIGDIR"
options=(--root "$project_root" --study "$study" --data-root "$data_root"
  --job-index "$SLURM_ARRAY_TASK_ID" --device cuda --num-workers 0)
if [[ "$resume" == true ]]; then options+=(--resume); fi
runner=$(python - "$study" <<'PY'
import json,sys
from pathlib import Path
p=json.loads((Path('runs')/sys.argv[1]/'protocol.json').read_text())
print('lpspecnet.native_representations' if p.get('kind')=='native_representations_v1' else 'lpspecnet.matched')
PY
)
python -u -m "$runner" run "${options[@]}"

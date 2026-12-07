#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
set -eo pipefail
[[ $# -eq 2 ]] || exit 2
cd "$1"
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${LP_CONDA_ENV:-texture_cnn}"
set -u
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/lp-select-${SLURM_JOB_ID}"
python -u -m lpspecnet.training_check select --root "$PWD" --study "$2"

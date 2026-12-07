#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -eo pipefail
[[ $# -eq 3 ]] || exit 2
cd "$1"
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${LP_CONDA_ENV:-texture_cnn}"
set -u
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/lp-timing-${SLURM_JOB_ID}"
python -u -m lpspecnet.inference_timing run --root "$PWD" --study "$2" --data-root "$3" --device cuda

#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
set -eo pipefail
[[ $# -eq 4 ]] || { echo 'Arguments: PROJECT_ROOT STUDY DATA_ROOT DIAGNOSIS_ID'; exit 2; }
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${LP_CONDA_ENV:-texture_cnn}"
set -u
cd "$1"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
python -u tools/diagnose_rotation.py --root "$1" --study "$2" --data-root "$3" \
  --diagnosis-id "$4" --job-index "$SLURM_ARRAY_TASK_ID" --device cuda

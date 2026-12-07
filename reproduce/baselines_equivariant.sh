#!/usr/bin/env bash
# Reproduces the E(2)-Steerable and RIC rows of the combined comparison table.
# Eight jobs produce 220 fits total and write results_equivariant/results_*.json.
# Original SLURM walltime requests sum to about 88 GPU-hours (upper bound).
# Setup: pip install --no-deps escnn==1.0.11
# Do not install lie_learn or py3nj; the trainer provides compatibility shims.

set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT=${DATA_ROOT:-./data}
export E2_WIDTH=18

# KTH-TIPS2-b: two models x 5 seeds x 4 folds = 40 fits.
python -u experiments/train_equivariant_natural.py --dataset kth --data_root "$DATA_ROOT/KTH-TIPS2-b" --model e2cnn_d8 --e2_width "$E2_WIDTH" --n_seeds 5 --epochs 50 --num_workers 8 --aug_mode norot --save_ckpt
python -u experiments/train_equivariant_natural.py --dataset kth --data_root "$DATA_ROOT/KTH-TIPS2-b" --model ric_r18 --n_seeds 5 --epochs 50 --num_workers 8 --aug_mode norot --save_ckpt

# UIUCTex: two models x 5 seeds x 10 splits = 100 fits.
python -u experiments/train_equivariant_natural.py --dataset uiuc --data_root "$DATA_ROOT/UIUCTex_merged" --model e2cnn_d8 --e2_width "$E2_WIDTH" --n_seeds 5 --epochs 50 --num_workers 8 --aug_mode norot --save_ckpt
python -u experiments/train_equivariant_natural.py --dataset uiuc --data_root "$DATA_ROOT/UIUCTex_merged" --model ric_r18 --n_seeds 5 --epochs 50 --num_workers 8 --aug_mode norot --save_ckpt

# DTD: two models x 3 seeds x 10 official splits = 60 fits.
python -u experiments/train_equivariant_natural.py --dataset dtd --data_root "$DATA_ROOT/dtd" --model e2cnn_d8 --e2_width "$E2_WIDTH" --n_seeds 3 --epochs 50 --num_workers 8 --aug_mode norot --save_ckpt
python -u experiments/train_equivariant_natural.py --dataset dtd --data_root "$DATA_ROOT/dtd" --model ric_r18 --n_seeds 3 --epochs 50 --num_workers 8 --aug_mode norot --save_ckpt

# Outex TC10: two models x 10 seeds = 20 fits; no augmentation is used.
python -u experiments/train_equivariant_natural.py --dataset outex --data_root "$DATA_ROOT/Outex-TC-00010" --model e2cnn_d8 --e2_width "$E2_WIDTH" --n_seeds 10 --epochs 50 --num_workers 8 --save_ckpt
python -u experiments/train_equivariant_natural.py --dataset outex --data_root "$DATA_ROOT/Outex-TC-00010" --model ric_r18 --n_seeds 10 --epochs 50 --num_workers 8 --save_ckpt

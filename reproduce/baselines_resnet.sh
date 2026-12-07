#!/usr/bin/env bash
# Reproduces the conventional-model portion of the combined comparison table.
# This source batch contains 24 log-polar spectrum jobs and 468 intended fits.
# Expected outputs: plots/*/results_*_spectrum*.json.
# Original SLURM walltime requests sum to about 168 GPU-hours (upper bound).

set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT=${DATA_ROOT:-./data}

# KTH-TIPS2-b: six models x 5 seeds x 4 folds = 120 fits.
python -u experiments/train_resnet_spectrum_natural.py --dataset kth --data_root "$DATA_ROOT/KTH-TIPS2-b" --model resnet18 --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset kth --data_root "$DATA_ROOT/KTH-TIPS2-b" --model blurpool_resnet18 --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset kth --data_root "$DATA_ROOT/KTH-TIPS2-b" --model squeezenet --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset kth --data_root "$DATA_ROOT/KTH-TIPS2-b" --model shufflenet_v2 --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset kth --data_root "$DATA_ROOT/KTH-TIPS2-b" --model mobilenet_v2 --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset kth --data_root "$DATA_ROOT/KTH-TIPS2-b" --model efficientnet_b0 --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt

# UIUCTex: six models x 5 seeds x 10 splits = 300 fits.
python -u experiments/train_resnet_spectrum_natural.py --dataset uiuc --data_root "$DATA_ROOT/UIUCTex_merged" --model resnet18 --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset uiuc --data_root "$DATA_ROOT/UIUCTex_merged" --model blurpool_resnet18 --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset uiuc --data_root "$DATA_ROOT/UIUCTex_merged" --model squeezenet --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset uiuc --data_root "$DATA_ROOT/UIUCTex_merged" --model shufflenet_v2 --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset uiuc --data_root "$DATA_ROOT/UIUCTex_merged" --model mobilenet_v2 --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset uiuc --data_root "$DATA_ROOT/UIUCTex_merged" --model efficientnet_b0 --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt

# DTD: six models x official splits 1-3 = 18 intended fits.
python -u experiments/train_resnet_spectrum_natural.py --dataset dtd --data_root "$DATA_ROOT/dtd" --model resnet18 --n_splits 3 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset dtd --data_root "$DATA_ROOT/dtd" --model blurpool_resnet18 --n_splits 3 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset dtd --data_root "$DATA_ROOT/dtd" --model squeezenet --n_splits 3 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset dtd --data_root "$DATA_ROOT/dtd" --model shufflenet_v2 --n_splits 3 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset dtd --data_root "$DATA_ROOT/dtd" --model mobilenet_v2 --n_splits 3 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt
python -u experiments/train_resnet_spectrum_natural.py --dataset dtd --data_root "$DATA_ROOT/dtd" --model efficientnet_b0 --n_splits 3 --num_workers 8 --epochs 50 --aug_mode norot --save_ckpt

# Outex TC10: six models x 5 seeds = 30 fits; no augmentation is used.
python -u experiments/train_resnet_outex_spectrum.py --data_root "$DATA_ROOT/Outex-TC-00010" --model resnet18 --n_seeds 5 --epochs 50 --num_workers 8 --save_ckpt
python -u experiments/train_resnet_outex_spectrum.py --data_root "$DATA_ROOT/Outex-TC-00010" --model blurpool_resnet18 --n_seeds 5 --epochs 50 --num_workers 8 --save_ckpt
python -u experiments/train_resnet_outex_spectrum.py --data_root "$DATA_ROOT/Outex-TC-00010" --model squeezenet --n_seeds 5 --epochs 50 --num_workers 8 --save_ckpt
python -u experiments/train_resnet_outex_spectrum.py --data_root "$DATA_ROOT/Outex-TC-00010" --model shufflenet_v2 --n_seeds 5 --epochs 50 --num_workers 8 --save_ckpt
python -u experiments/train_resnet_outex_spectrum.py --data_root "$DATA_ROOT/Outex-TC-00010" --model mobilenet_v2 --n_seeds 5 --epochs 50 --num_workers 8 --save_ckpt
python -u experiments/train_resnet_outex_spectrum.py --data_root "$DATA_ROOT/Outex-TC-00010" --model efficientnet_b0 --n_seeds 5 --epochs 50 --num_workers 8 --save_ckpt

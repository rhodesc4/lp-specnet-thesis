#!/usr/bin/env bash
# Reproduces the master ablation table: 56 configurations, 1,540 fits total.
# Expected outputs: plots/*/results.json, plots/*/results_uiuc.json,
# plots/*/results_dtd.json, and plots/*/results_outex.json.
# Original SLURM walltime requests sum to about 818 GPU-hours (upper bound).

set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT=${DATA_ROOT:-./data}

# KTH-TIPS2-b: 14 configurations x 5 seeds x 4 folds = 280 fits.
# KTH DSP configurations use the exact committed feature cache.

python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode cartesian --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode logpolar --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode logpolar --circular --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --dsp_only --dsp_cache cache/dsp_features.json --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode logpolar --blurpool --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode logpolar --circular --blurpool --num_workers 8 --epochs 50 --n_seeds 5 --aug_mode norot --save_ckpt # <-- main-table champion (CNN)
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode cartesian --use_dsp --n_seeds 5 --dsp_cache cache/dsp_features.json --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode cartesian --use_dsp --fusion gated --n_seeds 5 --dsp_cache cache/dsp_features.json --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode logpolar --use_dsp --n_seeds 5 --dsp_cache cache/dsp_features.json --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode logpolar --use_dsp --fusion gated --n_seeds 5 --dsp_cache cache/dsp_features.json --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode logpolar --use_dsp --circular --n_seeds 5 --dsp_cache cache/dsp_features.json --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode logpolar --use_dsp --circular --fusion gated --n_seeds 5 --dsp_cache cache/dsp_features.json --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode logpolar --use_dsp --circular --blurpool --dsp_cache cache/dsp_features.json --num_workers 8 --epochs 50 --n_seeds 5 --aug_mode norot --save_ckpt # <-- main-table champion (dual)
python -u experiments/train_kth.py --data_root "$DATA_ROOT/KTH-TIPS2-b" --fft_mode logpolar --use_dsp --circular --blurpool --fusion gated --n_seeds 5 --dsp_cache cache/dsp_features.json --num_workers 8 --epochs 50 --aug_mode norot

# UIUCTex: 14 configurations x 5 seeds x 10 splits = 700 fits.
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode cartesian --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode logpolar --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode logpolar --circular --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --dsp_only --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode logpolar --blurpool --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode logpolar --circular --blurpool --num_workers 8 --epochs 50 --n_seeds 5 --aug_mode norot --save_ckpt # <-- main-table champion (CNN)
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode cartesian --use_dsp --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode cartesian --use_dsp --fusion gated --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode logpolar --use_dsp --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode logpolar --use_dsp --fusion gated --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode logpolar --use_dsp --circular --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode logpolar --use_dsp --circular --fusion gated --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode logpolar --use_dsp --circular --blurpool --num_workers 8 --epochs 50 --n_seeds 5 --aug_mode norot --save_ckpt # <-- main-table champion (dual)
python -u experiments/train_uiuc.py --data_root "$DATA_ROOT/UIUCTex_merged" --fft_mode logpolar --use_dsp --circular --blurpool --fusion gated --n_seeds 5 --num_workers 8 --epochs 50 --aug_mode norot

# DTD: 14 configurations x 3 seeds x 10 official splits = 420 fits.
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode cartesian --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode logpolar --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode logpolar --circular --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --dsp_only --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode logpolar --blurpool --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode logpolar --circular --blurpool --fold_val_into_train --num_workers 8 --epochs 50 --n_seeds 3 --aug_mode norot --save_ckpt # <-- main-table champion (CNN)
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode cartesian --use_dsp --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode cartesian --use_dsp --fusion gated --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode logpolar --use_dsp --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode logpolar --use_dsp --fusion gated --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode logpolar --use_dsp --circular --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode logpolar --use_dsp --circular --fusion gated --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode logpolar --use_dsp --circular --blurpool --fold_val_into_train --num_workers 8 --epochs 50 --n_seeds 3 --aug_mode norot --save_ckpt # <-- main-table champion (dual)
python -u experiments/train_dtd.py --data_root "$DATA_ROOT/dtd" --fft_mode logpolar --use_dsp --circular --blurpool --fusion gated --fold_val_into_train --n_seeds 3 --num_workers 8 --epochs 50 --aug_mode norot

# Outex TC10: 14 configurations x 10 seeds = 140 fits.
# Outex intentionally uses no augmentation: rotations are part of the benchmark.
# These commands come from the 10-seed checkpoint reruns; node-local staging and
# thread-control exports from the cluster jobs were intentionally removed.
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode cartesian --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode logpolar --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode logpolar --circular --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --dsp_only --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode logpolar --blurpool --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode logpolar --circular --blurpool --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt # <-- main-table champion (CNN)
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode cartesian --use_dsp --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode cartesian --use_dsp --fusion gated --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode logpolar --use_dsp --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode logpolar --use_dsp --fusion gated --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode logpolar --use_dsp --circular --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode logpolar --use_dsp --circular --fusion gated --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode logpolar --use_dsp --circular --blurpool --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt # <-- main-table champion (dual)
python -u experiments/train_outex.py --data_root "$DATA_ROOT/Outex-TC-00010" --fft_mode logpolar --use_dsp --circular --blurpool --fusion gated --n_seeds 10 --num_workers 8 --epochs 50 --save_ckpt

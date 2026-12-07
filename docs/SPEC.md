# SPEC — Texture project improvement pass (v2)

Goal: implement the validated improvements from the v1 review so the user can rerun training. All experiments grayscale. Every behavioral change sits behind a CLI flag; old configs remain reproducible by default (except pure bug fixes).

## Interface contracts

### model.py
- `class BlurPool2d(nn.Module)`: `__init__(self, channels, circular=True)`. Frozen separable Tri-3 kernel [1,2,1]⊗[1,2,1]/16 as buffer shape (C,1,3,3). Forward: pad H circular(1,1) iff circular else reflect, pad W reflect(1,1); depthwise conv2d stride=2. Zero params.
- `class DownBlock(nn.Module)`: `__init__(in_ch, out_ch, circular=False, blurpool=False, k=3)`. blurpool=False → identical to old `make_conv(s2)+BN+ReLU`. blurpool=True → conv(s1, same padding scheme)→BN→ReLU→BlurPool2d(circular=circular).
- `CNNBranch(..., blurpool=False, blurpool_stem=False)`: stages use DownBlock when blurpool else legacy path; stem 5x5 s2 unchanged unless blurpool_stem (then conv s1→BN→ReLU→BlurPool2d).
- `TextureClassifier(..., blurpool=False, blurpool_stem=False)` passes through; `dsp_dim` default 80→46; docstrings fixed; forward guards: if use_cnn assert spectrum is not None; if use_dsp assert dsp is not None.
- Param counts must be IDENTICAL with blurpool on/off (blur kernel is a buffer).

### preprocess.py
- `compute_fft_magnitude(img, window=False)`: window=True → subtract mean, apply 2D Hann before fft2. `cartesian_fft(img, output_size, window=False)`, `logpolar_fft(img, angular_bins, radial_bins, window=False)`. Default off.

### extract_features.py
- Fix deprecated `numpy.matlib` import.
- `dominant_peak_freq`: mask one half-plane (kills Hermitian mirror duplicates) + greedy NMS (min_sep=5 px). Same return shape (n_peaks,).
- `dominant_orientations`: adjacent-bin suppression. Same return shape.
- DSP feature dim stays 46/144. NOTE: values change → old dsp caches must be regenerated.

### dataset.py (KTH) & uiuc_dataset.py (UIUC/DTD/Outex share UIUCDataset)
- New ctor args: `theta_roll_aug=False`, `window=False`.
- theta_roll_aug (only when augment=True and fft_mode=="logpolar"): after computing spectrum, roll along axis 0 by randint(0,H) (exact rotation); 50% chance of flip along theta axis. DSP features unchanged (documented).
- KTH dataset: validate dsp cache dim on load; warn once per dataset on cache miss.

### train.py (shared helpers + KTH harness)
- `seed_all(seed)`; `evaluate(..., tta=0)`: tta>0 → average softmax over tta evenly spaced theta rolls (CNN logpolar only; DSP input passed through unchanged); returns same tuple.
- KTH run_cross_validation: hold out last train sample as val; fit on 2 samples; select best epoch on VAL; report test once. CLI: --blurpool, --blurpool_stem, --theta_roll_aug, --window, --tta N, --seed S.

### train_uiuc.py
- Per split: hold out 5 of 20 train imgs/class as val (seeded, paired across configs); select on val; test once. seed_all(seed) per (config, split). Same new CLI flags.

### train_dtd.py
- Default: train on train partition, select best epoch on VAL partition, test once. `--fold_val_into_train` restores old merge but then final-epoch eval only (no selection). Same new CLI flags.

### train_outex.py
- Already final-epoch clean; add flags + `--consistency`: after final eval, for CNN-logpolar configs compute argmax agreement between preds and preds on theta-rolled inputs, rolls at {25,50,100} bins; store mean in results JSON as "rotation_consistency".

## Verification
- All modules import; TextureClassifier param counts identical blurpool on/off; forward/backward smoke; BlurPool shift-consistency check; tiny end-to-end Outex + KTH runs on synthetic data trees.

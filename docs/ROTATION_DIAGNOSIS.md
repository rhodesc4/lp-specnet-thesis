# Bounded inference-only rotation diagnosis

## Why this follows the audit

The forensic audit's section 10, row 3 ("Mechanism: paired inference"), explicitly calls for same-source rolls versus image warps, representation/stagewise logit errors, and no-op/correct-center controls. Section 9, Direction 1, specifies freshly rendered continuous gratings as interpolation-free controls. Section 5.4 warns that image warps change finite content as well as interpolate it.

This follow-up implements those existing diagnostic requirements. Choosing five angles around the observed 45°/135° dips is a new, explicit post-result narrowing of that work. It is not a pre-registered independent confirmation and not an automatic next training gate. The 150-epoch pilot failed the proposed +2 percentage-point Fourier robustness gate; this diagnosis cannot erase that result. Support/weighting training, KTH confirmation and architecture/fusion sweeps remain deferred.

## Fixed scope

- Six existing final checkpoints from `outex_lp_150_v1`: two LP representations, three paired seeds. No optimizer, backward pass, augmentation training or new checkpoints.
- All 3,840 registered held-out source images, with exactly their original IDs and labels; no training-image fallback. Translations are fixed at zero to isolate the angle-dependent discrepancy already observed. This is not a repeat of the full robustness grid or a new primary endpoint.
- Angles 0°, 45°, 90°, 135°, 180°. At 200 angular bins these map to exact shifts 0, -25, -50, -75, -100. The sign follows image coordinates and is tested, not selected to minimize errors.
- Physical images use the archived bilinear/reflect-border transform with pixel center `(n-1)/2`. No-op identity and 90° equality to `rot90` are checked. Regenerated physical class predictions must reproduce the registered results at these angles; a discrepancy stops the diagnostic rather than silently changing the evaluation.
- Stage comparisons: input, stem, stages 1–3, global pool, logits. Each physical-path activation is compared with the activation obtained by feeding the exact angular roll of the same original LP input. Both have the same nominal orientation; no fractional feature-map alignment is introduced. This measures propagation of the input discrepancy, not exact layerwise equivariance. Save per-source RMS and relative L2, not full activations.
- Save probability total variation against the native and rolled inputs, plus compact predicted labels. Relative L2 divides by reference RMS with a `1e-12` floor; inspect RMS alongside it. Cross-layer units and denominators differ, so rising/falling relative error alone is not causal amplification/suppression evidence.
- Twelve fixed continuous, two-frequency synthetic gratings: primary frequencies 4, 12, 32 cycles/image width × orientations 0°, 17°, 43°, 71°. Amplitudes 70 and 30, offset 128; second frequency 0.65 times primary, orientation offset 61°, fixed phases 0.3 and 1.1 radians. Analytic rotation samples the continuous field directly. Compare fresh renders, finite-image warps and exact LP rolls. Save valid-interior and border-region image RMSE separately.
- Synthetic inputs have no Outex class labels. Their classifier outputs are sensitivity probes only. Fresh rendering removes image-warp interpolation/reflected filling, but still has finite square support, FFT sampling, LP interpolation and possible aliasing. It does not isolate every preprocessing mechanism or establish a natural-texture cause by itself.

## Output and immutability

```
runs/outex_lp_150_v1/slurm/rotation_<array>_<index>.out/.err
results/outex_lp_150_v1/diagnostics/rotation_v1/
  spatial_logpolar__seed-0000000042/
    heldout.npz
    synthetic.npz
    metadata.json
    diagnose_rotation.py
    evaluate_training_checkpoints.py
    complete.json
  ... five other runs ...
  analysis/v1/
    SUMMARY.md
    stage_metrics.csv
    class_accuracy.csv
    analysis_manifest.json
    figures/  (five PNG/PDF pairs)
```

Inference runs in a separate process against the source snapshot saved with the training study. Checkpoint, dataset and model hashes are checked; model state must remain unchanged. New scripts are saved with output checksums. Existing result folders are refused. A failed job has no `complete.json`; inspect logs before retrying under a new diagnosis ID. Do not pull code while diagnostics are running. Successful original training and results remain untouched.

Storage is bounded: compact per-image metrics/predicted labels only, no feature maps, checkpoints or full score vectors. The held-out arrays are roughly 10 MB across six runs before compression, plus provenance and tiny synthetic arrays; measure actual disk usage after completion.

## Pull and submit on cluster

From the cluster repository, with prior jobs finished:

```bash
git pull --ff-only
mkdir -p runs/outex_lp_150_v1/slurm
sbatch --array=0-5%6 --job-name=lp_rotation_diag --chdir="$PWD" \
  --output="$PWD/runs/outex_lp_150_v1/slurm/rotation_%A_%a.out" \
  --error="$PWD/runs/outex_lp_150_v1/slurm/rotation_%A_%a.err" \
  slurm/jobs/diagnose_rotation.slurm \
  "$PWD" outex_lp_150_v1 "$PWD/data/Outex-TC-00010" rotation_v1
squeue -r -u "$USER"
```

No CPU preparation step or new study is needed. This is a six-task inference array; all six may run simultaneously, subject to scheduler resources. It requests one GPU, four CPUs, 16 GB RAM and a four-hour ceiling per task. The job script activates `texture_cnn` (or `LP_CONDA_ENV` if explicitly set).

## Validate and transfer only this diagnostic

After the array finishes, on the cluster in the repo:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
python tools/analyze_rotation_diagnosis.py \
  --results results/outex_lp_150_v1 --diagnosis-id rotation_v1 --check-only
du -sh results/outex_lp_150_v1/diagnostics/rotation_v1
pwd
```

Stop if validation fails. This checks small result arrays and does not run inference or make plots.

On your Mac, replace the login/path below with your real cluster values. Run the transfer once; the guard prevents merging an existing local diagnostic:

```bash
cd "/path/to/lp-specnet-thesis"
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/absolute/path/to/lp-specnet-thesis"
mkdir -p results/outex_lp_150_v1/diagnostics
test ! -e results/outex_lp_150_v1/diagnostics/rotation_v1 && \
  scp -r "${CLUSTER_LOGIN}:${CLUSTER_PROJECT}/results/outex_lp_150_v1/diagnostics/rotation_v1" \
  results/outex_lp_150_v1/diagnostics/
python tools/analyze_rotation_diagnosis.py \
  --results results/outex_lp_150_v1 --diagnosis-id rotation_v1 --analysis-id v1
```

Use the local Python environment that ran the previous analysis. The already-imported 150-epoch study supplies provenance; do not repack/reimport the whole study. The analyzer validates every input before producing five figure sets: held-out accuracy, prediction discrepancy, stage discrepancy, synthetic representation discrepancy, and synthetic resampling error. Bands show seed ranges, never confidence intervals. Synthetic plots are diagnostics, not recognition performance. Refuse output reuse; revised presentation gets a new analysis ID.

## Stop and interpretation rule

This is one bounded diagnostic pass, not a search for a favorable transform. After it returns, decide whether the evidence locates a useful mechanism:

1. Large physical-vs-roll input discrepancy already places a mismatch before the CNN; later errors describe propagation, not proof of which preprocessing operation caused it.
2. Small exact-roll output changes with much larger physical changes argue against treating circular-padding architecture search as the next priority.
3. Compare warped and freshly rendered synthetic inputs, including valid interior versus changed borders. Persistence under fresh rendering means image-warp interpolation alone is insufficient as an explanation; reduction supports a role for resampling/content changes but needs natural-data corroboration.
4. If the pattern remains ambiguous, document that limit and stop this diagnostic branch. Do not automatically add angles, seeds, warps, training epochs or architectures. Any subsequent experiment needs a distinct falsifiable question and an explicit decision.

The current Outex robustness result remains reported regardless of the diagnosis. Neither a numerical discrepancy nor a synthetic success rescues a universal Fourier invariance claim.

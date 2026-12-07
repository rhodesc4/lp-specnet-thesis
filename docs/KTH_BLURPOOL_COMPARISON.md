# KTH BlurPool comparison — eight new fits, no augmentation

Study: `kth_blurpool_224_v1`. Config: `configs/matched_kth_blurpool_224.json`.
Reference: completed `kth_backbone_224_v1`.

| Cell | LP-SpecNet | SqueezeNet 1.1 |
|---|---|---|
| Circular padding, BlurPool off | Reuse four completed specimen folds | Reuse four completed specimen folds |
| Circular padding AND BlurPool on | Four new specimen folds | Four new specimen folds |

This already includes **both components on**. Eight new fits complete the
comparison; no BlurPool-only or neither-component arm is added. The question is
whether adding BlurPool improves recognition when angular circular padding is
already present. This does not estimate the full circular-padding × BlurPool
interaction, which would require the other cells.

## Fixed protocol

- LP-SpecNet CNN-only and scratch SqueezeNet 1.1; same learned initialization
  within each backbone, seed 42. No pretraining, DSP or training augmentation:
  no rotations, polar rolls, translations or flips.
- Same 224×224 spatial ordinary-polar input, grayscale/center-square crop,
  bilinear resize, common radial support and per-image min-max normalization.
- Four held-out specimen folds a–d, 3,564 train / 1,188 test images per fold,
  all 11 materials and acquisition scales. Original files/splits must exactly
  match the saved reference manifest. Training folds overlap.
- Circular padding stays on along the angular axis; radius never wraps.
  BlurPool uses the existing Outex treatment: fixed Tri-3 filtering at all four
  stride-two downsamplings, **including the stem**, in both backbones. It changes
  downsampling, not learned parameter count. SqueezeNet's original unpadded
  stem/max-pools remain unpadded; added BlurPool filters use circular angles.
- Adam LR 0.0001, weight decay 0.0001, batch 32, cosine schedule, **300 epochs**.
  FP32, same batch order per fold and final incomplete batch dropped. The recipe
  is fixed from the prior Outex check; no KTH-specific tuning or new pilots.
- **Final checkpoint only.** Primary: native balanced accuracy, BP on minus off
  within each backbone, reported for all four folds and averaged over folds.
  Secondary: mean/worst balanced accuracy over the same 13 synthetic evaluation
  rotations (0–180° every 15°), plus prediction consistency. No translations;
  zero exact roll is a sanity check. These rotations are never training input.
- Training-mode and clean evaluation-mode training loss/accuracy every epoch.
  Convergence flags: final eval-train accuracy below 99%, or relative fitted
  loss decline above 5% over the last 25 epochs when mean loss exceeds 0.001.
  Inspect curves/absolute loss; no automatic extensions or extra fits.

Preparation verifies all archived reference hashes and unchanged shared
training/model/data/evaluation code, allowing the new registration/guards and
unrelated analysis/timing additions. It freezes reference metadata, histories
and semantic predictions (compatible with compact transfer). Software versions
must match; workers check software/device settings, learned initialization and
parameter count **before training**. GPU models may differ, as in the original
reference, and are disclosed in per-run results. If a check fails, inspect the
cause and restore the matching environment/source; do not bypass it or silently
replace the controls with new fits.

Interpret this as a bounded follow-up informed by inspected results. Fold SD
is descriptive, not a confidence interval; one seed cannot establish variation
across initializations. Improved consistency alone is not improved recognition.
There is no automatic publication gate or claim of a KTH-optimal recipe.
BlurPool adds computation: the previous BlurPool-off latency gains do not apply
to these models. No new timing sweep is included.

## Cluster: pull and prepare on a CPU node

On the login node:

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

Inside that CPU allocation, activate the environment **there**:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-prepare-$USER"

python -m lpspecnet.matched prepare \
  --study kth_blurpool_224_v1 \
  --data-root "$PWD/data/KTH-TIPS2-b" \
  --config configs/matched_kth_blurpool_224.json
```

Keep `results/kth_backbone_224_v1/` present, including its provenance and eight
completed result directories. No reference checkpoints are needed. Preparation
checks data/control results and freezes the new study; it does not train.
After successful preparation (eight **new** jobs), return to the login node:

```bash
exit
```

## Login node: submit all eight

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn

LP_MAX_PARALLEL=8 bash slurm/submit_matched.sh \
  kth_blurpool_224_v1 "$PWD/data/KTH-TIPS2-b"
squeue -r -u "$USER"
```

All eight are eligible to run concurrently, subject to available GPUs. Indices
0/1 = fold a, 2/3 = b, 4/5 = c, 6/7 = d; LP-SpecNet then SqueezeNet in each pair.
The existing worker activates the environment inside each allocation and asks
for 1 GPU, 8 CPUs, 32 GB and 8 hours. Do not edit/pull source after preparation
until completion. Submit once; inspect `runs/kth_blurpool_224_v1/submissions.tsv`
before retrying. Add `--dry-run` to preview without submission.

```bash
PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
  python -m lpspecnet.matched status --study kth_blurpool_224_v1
```

Logs live in `runs/kth_blurpool_224_v1/slurm/`; named run directories contain
checkpoints/resume state. If a job times out, check that it has stopped, then
resume **only its index** with the same GPU model/runtime as its saved metadata:

```bash
# Example only: unfinished index 3.
LP_MAX_PARALLEL=8 bash slurm/submit_matched.sh \
  kth_blurpool_224_v1 "$PWD/data/KTH-TIPS2-b" --resume --indices 3
```

Resume continues the same fit, not an additional fit. Completed runs refuse overwrite.

## After all eight finish: compact export on a CPU node

Request the CPU allocation and activate the environment as in step 2, then:

```bash
python tools/transfer_matched.py pack --study kth_blurpool_224_v1 \
  --output exports/kth_blurpool_224_v1_compact.tar.gz
du -h exports/kth_blurpool_224_v1_compact.tar.gz
exit
```

The archive contains only the new study. No checkpoints; class scores become
compact class predictions. All histories, conditions and provenance remain.
The completed circular-only reference already on the Mac is reused there.

## Mac: copy, import and analyze

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/kth_blurpool_224_v1_compact.tar.gz" incoming/

PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/kth_blurpool_224_v1_compact.tar.gz
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/kth_blurpool_224_v1 \
  --reference-results results/kth_backbone_224_v1 --analysis-id v1
```

Outputs: `results/kth_blurpool_224_v1/analysis/v1/`: summary, input hashes,
per-run/aggregate/paired metrics, convergence flags and four native confusion
matrices. `figures/` contains PNG + PDF versions of six figures: native/worst
fold accuracy, synthetic-rotation accuracy/consistency, and four convergence
figures (two modes per backbone). Colors identify specimen folds; solid = BP
on/new, dashed = BP off/reused. Epoch coordinates are numeric. No test-accuracy
learning curve is inferred from final-only evaluations. Reanalysis requires a
new analysis ID to preserve the old outputs.

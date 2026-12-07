# Bounded KTH backbone comparison

Study: `kth_backbone_224_v1`. Config: `configs/matched_kth_backbone_224.json`.
Exactly **eight fresh fits**: LP-SpecNet and SqueezeNet 1.1 × held-out specimen
folds a–d × seed 42. This carries the Outex training-check recipe to unseen KTH
specimens; it does not tune either model on KTH.

## Fixed design

- Same four specimen folds and raw data inspection as `kth_polar_v1`. Each fold
  holds out one specimen letter within each of 11 materials, trains on the
  other three, and retains all acquisition scales. There are 3,564 training
  and 1,188 test images per fold; each image is tested once per backbone across
  all folds. Byte-identical images crossing specimens/classes are rejected.
- Identical grayscale, center-square crop, bilinear 224×224 resize, spatial
  ordinary (linear-radius) polar input, and per-image min-max normalization.
- Angular circular padding on; BlurPool off, including the stem. Same shared
  backbone implementations as the Outex check, with 11-class heads. SqueezeNet
  keeps its Fire blocks, unpadded stem/max-pools, dropout and classifier ReLU;
  architecture-specific batch normalization/dropout differences are retained.
- Scratch initialization, Adam, LR **0.0001 for both**, cosine decay, weight
  decay 0.0001, batch 32, **300 epochs**, FP32, no augmentation/pretraining/DSP.
  The shared loader drops the final incomplete training batch, identically
  for both models (111 batches per epoch); evaluation includes every image.
- The learning rate was selected on Outex in `outex_training_check_v1`. No KTH
  pilots, validation-driven selection, new learning rates, seeds, component
  cells or epoch extensions. Training budget is identical within each fold.
- Only the final epoch is tested. Native unseen-specimen balanced accuracy is
  primary. Secondary: 13 additional synthetic image rotations, 0–180° every
  15°, zero translation. Exact-roll output contains zero roll only as a sanity
  check; this is not another roll/translation sweep.

This changes the backbone while holding input and selected components fixed.
Historical 200-pixel KTH polar/log-polar fits are not reused or pooled. There
is no dependency on the older KTH checkpoints or the local Outex result files.

Review convergence before interpreting a win: training-mode and evaluation-mode
training loss/accuracy are logged every epoch. The existing diagnostics flag
final eval-train accuracy below 99%, or a fitted relative loss decline above
5% over the last 25 epochs when mean loss exceeds 0.001. Inspect the absolute
loss and curves; flags do not authorize extra fits or epochs. Test metrics are
not logged each epoch or used to choose a checkpoint.

Report each paired fold, mean native difference, mean worst-rotation difference,
and fold SD. One seed does not estimate optimization variability, and the
training folds overlap. Do not report a population confidence interval or claim
unseen-scale transfer, an optimal KTH recipe, or edge-device performance. This
follow-up tests a recipe informed by Outex; it is not a fresh independent model
design. No automatic pass/fail publication gate is applied.

## Cluster login node: pull and request CPU preparation

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

Inside that CPU allocation:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-prepare-$USER"

python -m lpspecnet.matched prepare \
  --study kth_backbone_224_v1 \
  --data-root "$PWD/data/KTH-TIPS2-b" \
  --config configs/matched_kth_backbone_224.json
```

This is the raw data path recorded by the earlier successful KTH runs. It must
directly contain the 11 material directories. Preparation inspects data and
freezes the manifest/config/source; it does not train. Expect **8 jobs**.
After successful preparation:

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
  kth_backbone_224_v1 "$PWD/data/KTH-TIPS2-b"

squeue -r -u "$USER"
```

Indices 0/1 hold out a, 2/3 b, 4/5 c, and 6/7 d; each pair is LP-SpecNet then
SqueezeNet. All eight may run concurrently, subject to scheduler availability.
The existing worker `slurm/jobs/matched_outex.slurm` handles both datasets,
activates `texture_cnn` inside each allocation, and requests 1 GPU, 8 CPUs,
32 GB, 8 hours per fit. No new Slurm worker or manual array editing is needed.
Do not pull/edit source between preparation and completion. Submit once;
inspect `runs/kth_backbone_224_v1/submissions.tsv` before retrying a submission.
Use `--dry-run` to preview the array without submitting.

Status and logs:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m lpspecnet.matched status --study kth_backbone_224_v1
```

Logs: `runs/kth_backbone_224_v1/slurm/`. Checkpoints and resume state remain in
each named run directory. If a fit times out, inspect its log and status, then
resume only that unfinished index after verifying it is no longer running:

```bash
# Example only: resume index 3 if that is the failed/unfinished fit.
LP_MAX_PARALLEL=8 bash slurm/submit_matched.sh \
  kth_backbone_224_v1 "$PWD/data/KTH-TIPS2-b" --resume --indices 3
```

Resume continues the same fit and its optimizer/scheduler/RNG state; it is not
an extra fit. Completed results refuse overwrite. The saved runtime must match,
including GPU model; inspect the recorded hardware before resubmitting.

## After all eight complete: pack on a CPU node

Request a CPU allocation and activate the environment as in step 2, then:

```bash
python tools/transfer_matched.py pack --study kth_backbone_224_v1 \
  --output exports/kth_backbone_224_v1_compact.tar.gz
du -h exports/kth_backbone_224_v1_compact.tar.gz
exit
```

Packing validates the whole study. Checkpoints are excluded by default and
class-score arrays are compacted to predicted classes; histories, environment,
source provenance and result integrity information are retained.

## Mac: copy, import and analyze

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/kth_backbone_224_v1_compact.tar.gz" incoming/

PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/kth_backbone_224_v1_compact.tar.gz
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/kth_backbone_224_v1 --analysis-id v1
```

Everything stays under `runs/kth_backbone_224_v1/` and
`results/kth_backbone_224_v1/`, with backbone/components/fold/seed in run names.
`analysis/v1/` contains a summary, provenance, per-run/aggregate metrics,
paired fold differences, convergence checks, per-angle metrics, class names,
and two native confusion-matrix CSVs (true rows, predicted columns).
Four figures are saved as PNG and PDF: training-mode convergence,
evaluation-mode training convergence, paired fold accuracy, and synthetic
rotation accuracy/consistency (mean plus fold range). No old artifacts are
overwritten, and no extra training or checkpoint evaluation is required.

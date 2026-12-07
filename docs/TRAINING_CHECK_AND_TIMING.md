# Twelve-fit training check and inference timing

Two independent new studies preserve the original 24-fit ablation:

- `outex_training_check_v1`: six validation-only learning-rate pilots, then six fresh final fits.
- `outex_squeezenet_timing_v1`: one exclusive GPU job, eight existing seed-42 checkpoints, no training.

Do not change source or pull new commits after preparing either study until its jobs finish.

## Registered training check

Both backbones receive the same one-channel **224×224 spatial ordinary polar**
input with **angular circular padding on and BlurPool off**. No DSP, Fourier,
pretraining, augmentation or extra architecture changes. The choice of
circular-only was informed by the earlier results and is an exploratory
follow-up, not an independently chosen confirmatory comparison.

| Stage | Training data | Settings | Fits |
|---|---|---|---:|
| Pilot | 384 official training patches; 96 held out for validation | Two backbones × learning rates 1e-4, 3e-4, 1e-3; seed 42 | 6 |
| Final | All 480 official training patches | Selected LR separately for each backbone; seeds 42, 43, 44 | 6 |

All fits start from scratch and run **300 epochs**, Adam, weight decay 1e-4,
batch 32, cosine LR decay, FP32. The pilots have 12 optimizer updates per epoch;
final fits have 15. Each architecture receives the same candidate rates and
training budget. The old 150-epoch runs remain a separate fixed-recipe result.

The validation split is fixed with seed 2026, stratified at 16 train / 4 validation
patches per class. Only official training IDs enter it. Identical bytes across
pilot train/validation are rejected. Physical-source/specimen groups are not
supplied, so this is patch-level validation, not unseen-specimen validation.
All validation images retain their native zero-degree acquisition orientation;
no synthetic-rotation criterion is used for LR selection.

Pilots log training-mode and evaluation-mode training metrics plus validation
loss/accuracy each epoch. They **never score official test images**. Selection
uses final-epoch validation balanced accuracy, then lower validation loss, then
lower learning rate for ties. No best-epoch checkpoint selection, test metrics,
manual overrides, additional candidates or automatic extensions are allowed.

The selector requires all six pilots, validates prediction/history agreement,
and writes the same immutable `selection.json` to runs and result provenance.
Final jobs verify that selection before training or resuming. They retrain
fresh on all 480 images; they do not continue the pilot checkpoints. After
300 epochs, each final fit uses the existing native, synthetic rotation /
translation, and exact-roll evaluation on the same official held-out images.
The original arrays are 0–5 for pilots and 6–11 for final fits.

Convergence analysis keeps the original transparent diagnostic thresholds:
final evaluation-mode train accuracy below 99%, or continuing relative loss
improvement over the last 25 epochs. Read the absolute losses and curves too:
a small decline in loss near zero does not mean a model failed to fit.

## Registered inference timing

The timing job reads **all eight component/backbone variants at seed 42** from
`outex_squeezenet_224_v1`. Timing different seeds adds little architectural
information, so it does not time all 24 checkpoints. It validates source,
checkpoint, job and final-state hashes; executes the archived original model
code in a subprocess; and checks batch-one predictions against saved native
predictions. No checkpoints are rewritten or transferred to the Mac.

All variants run sequentially on **one CUDA device in one exclusive Slurm
allocation**, with FP32 eager inference, batch 1, one Torch CPU thread, one
OpenCV thread, TF32 off and the original deterministic settings. There are
three fixed randomized rounds; each stage receives 50 warm-up calls followed
by 200 measured samples per variant per round. The model is in evaluation /
inference mode. CPU/GPU completion is synchronized around measurements.

Four stages are measured independently:

1. Preprocessing: decoded PIL image → grayscale/crop/resize → polar tensor array.
2. Host-to-device upload of a prepared input tensor (pageable CPU memory).
3. Network execution with one input already resident on the device.
4. Decoded image → complete preprocessing → upload → network → returned CPU logits.

The last stage excludes disk access, image decoding, model loading, compilation
and warm-up. It is measured directly; stage medians must not be added to invent
an end-to-end estimate. Preprocessing/end-to-end cycle one fixed test image per
class, chosen by source ID; model-only uses one fixed resident image. There is
no input or checkpoint selection based on latency.

The job records every timing sample, pooled median and p95, variation of round
medians, CUDA allocator peak allocated/reserved memory, software/device/node,
thread counts, and GPU clocks/temperature/power snapshots when available.
Memory measurements cover the network with model and one resident input; they
are not host RAM, total GPU memory, end-to-end peak memory or energy estimates.
Instrumented operator profiles are collected after timing samples, including
padding, convolutions, BlurPool markers and preprocessing/transfer/network
markers. Nested profiler totals overlap; do not add them together.

This is an **Athena GPU baseline**, not an edge-device benchmark. The exclusive
allocation may wait longer for a free node. Actual target-device latency,
energy and deployment optimizations remain separate questions.

## Cluster login node: pull and request a CPU allocation

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

## Inside the CPU node: activate the environment and prepare both studies

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-prepare-$USER"

python -m lpspecnet.matched prepare \
  --study outex_training_check_v1 \
  --data-root "$PWD/data/Outex-TC-00010" \
  --config configs/matched_outex_training_check.json

python -m lpspecnet.inference_timing prepare \
  --study outex_squeezenet_timing_v1 \
  --source-study outex_squeezenet_224_v1
```

Both commands should succeed. Training preparation registers 12 jobs. Timing
preparation verifies the eight required `last.pt` files on the cluster. It
cannot use the checkpoint-free copy imported onto the Mac.

```bash
exit
```

## Back on the login node: queue the training pipeline and timing

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn

LP_MAX_PARALLEL=6 bash slurm/submit_training_check.sh \
  outex_training_check_v1 "$PWD/data/Outex-TC-00010"

bash slurm/submit_inference_timing.sh \
  outex_squeezenet_timing_v1 "$PWD/data/Outex-TC-00010"

squeue -r -u "$USER"
```

The first command queues **six parallel pilots → CPU selection → six parallel
final fits**. Pending finals with reason `Dependency` are expected. Finals
cannot run alongside pilots because their learning rates are not yet selected.
The timing job can run independently; its node is exclusive to avoid contention.
The training jobs retain the existing 1-GPU / 8-CPU / 32-GB / 8-hour defaults.
The timing job requests one GPU, 4 CPUs, 32 GB and 2 hours on an exclusive node.

Append `--dry-run` to either wrapper to preview without submitting. Each wrapper
records submission IDs and refuses a duplicate submission. If a submission
fails partway, inspect the submission record before taking any recovery action;
some earlier jobs may already be queued.

```bash
cat runs/outex_training_check_v1/pipeline_submission.tsv
cat runs/outex_squeezenet_timing_v1/timing_submission.tsv
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m lpspecnet.matched status --study outex_training_check_v1
python -m lpspecnet.matched status --study outex_squeezenet_timing_v1
```

## Recovery without extra fits

Never rerun a completed fit or submit over an active one. A failed pilot blocks
selection and final jobs through Slurm dependencies. Inspect the logs first.
Use the original `slurm/submit_matched.sh` with `--resume --indices INDEX_LIST`
to resume only failed training-check fits. It uses their original saved
optimizer, scheduler, dropout RNG and data-order state.

If a pilot was resubmitted as a **new** job ID, the old dependent selection and
final jobs will not automatically follow it. Cancel only those still-pending
dependent jobs using the IDs in `pipeline_submission.tsv`; after repaired pilots
complete, run the selector inside a CPU allocation:

```bash
python -m lpspecnet.training_check select --study outex_training_check_v1
```

Then submit only final indices that have never started:

```bash
LP_MAX_PARALLEL=6 bash slurm/submit_matched.sh \
  outex_training_check_v1 "$PWD/data/Outex-TC-00010" --indices 6-11
```

Use `--resume` with only the unfinished subset if some final fits already
started. Completed results and selection are immutable. Timing runs are not
resumed across allocations because that could mix devices or measurement
conditions. Preserve a failed timing study and prepare a new timing ID for a
complete retry. A timing retry adds no training fits.

## After completion: compact pack on a CPU node

Request a CPU allocation as in step 2, then activate the environment as in
step 3. Each pack validates all required outputs; partial studies are refused.

```bash
python tools/transfer_matched.py pack --study outex_training_check_v1 \
  --output exports/outex_training_check_v1_compact.tar.gz
python tools/transfer_matched.py pack --study outex_squeezenet_timing_v1 \
  --output exports/outex_squeezenet_timing_v1_compact.tar.gz

du -h exports/outex_training_check_v1_compact.tar.gz \
  exports/outex_squeezenet_timing_v1_compact.tar.gz
exit
```

No checkpoints are included. Validation score arrays are retained because
selection verification needs validation cross-entropy; these arrays are tiny.
Final physical/exact-roll scores are compacted to predicted classes as before.
Timing files contain scalar measurements and operator tables, not tensors.

## Mac: copy, import and analyze

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/outex_training_check_v1_compact.tar.gz" incoming/
scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/outex_squeezenet_timing_v1_compact.tar.gz" incoming/

PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/outex_training_check_v1_compact.tar.gz
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/outex_squeezenet_timing_v1_compact.tar.gz

"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/outex_training_check_v1 --analysis-id v1
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/outex_squeezenet_timing_v1 --analysis-id v1
```

Training output stays under `runs/outex_training_check_v1/` and
`results/outex_training_check_v1/`, with `pilot__...` and `final__...` run names.
Its `analysis/v1/` contains pilot selection, final metrics, paired differences,
convergence diagnostics, transformation metrics, and eight PNG/PDF figures:
pilot validation, both training modes for each phase, final accuracy, physical
rotations and exact rolls.

Timing output stays under `runs/outex_squeezenet_timing_v1/` and
`results/outex_squeezenet_timing_v1/`. The `benchmark/` directory contains
`timings.csv`, `memory.json`, `profiles.json`, metadata, environment and completion
hashes. Its `analysis/v1/` contains `latency_summary.csv`, `memory.csv` on CUDA,
a summary and PNG/PDF latency figure. Frozen original source provenance is
retained without weights. Existing studies and analyses refuse overwrites.

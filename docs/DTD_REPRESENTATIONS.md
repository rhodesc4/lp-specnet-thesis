# DTD RGB: fixed six-representation comparison

Completed and reviewed 1 November 2026: **180 fits**, all at epoch 300.
This page preserves the baseline workflow. Next is the separately registered
[60-fit SP/FLP component comparison](DTD_POLAR_COMPONENTS.md); do not rerun
this completed baseline.

| Setting | Value |
|---|---|
| Study | `dtd_representations_rgb_224_v1` |
| Dataset root | `data/dtd`, containing `images/` and `labels/` |
| Models | LP-SpecNet CNN only, SqueezeNet 1.1, ResNet-18 |
| Inputs | Spatial/Fourier magnitude × Cartesian/ordinary polar/log-polar |
| Budget | 6 inputs × 3 models × 10 official splits = 180 fits |
| Color / geometry | RGB, common center-square crop and bilinear resize to 224×224 |
| Partitions | Official splits 1–10: 1,880 train / 1,880 diagnostic validation / 1,880 official test |
| Initialization | Scratch, paired seed 42; no extra seed multiplier |
| Training | 300 epochs, Adam lr 1e-4, weight decay 1e-4, cosine, batch 32/drop_last, FP32 |
| Components / augmentation | Circular padding OFF, BlurPool OFF; no augmentation or DSP |
| Checkpoint | Fixed epoch 300; validation is diagnostic, no early stopping or test selection |
| Evaluation | Native balanced accuracy and 13 additional synthetic rotations, 0–180° in 15° steps |

Preserve the official 5,640 source images and all three RGB channels; naturally
grayscale DTD images have three equal channels. Fourier transforms use spatial
axes independently per channel, followed by the shared global per-image min/max.
This is the existing recipe, not a newly tuned DTD method. Old train-plus-validation
paper results are not controls for this train-only matrix.

## Exact-duplicate handling and convergence

The earlier source audit found 17 exact duplicate pairs. The frozen primary
test mask excludes pixel identities found in train/validation, then retains
one path per remaining test identity. Split 1–10 primary test counts are
1870, 1872, 1874, 1874, 1873, 1870, 1871, 1872, 1870, 1867. All 47 classes remain.
Also report the full official 1,880-image test score, using the same predictions.
Never label the screened result as an unmodified official DTD score.

Validation remains the full official set, has known duplicate overlap, and is
diagnostic only. Saved figures include training-mode, clean-training and validation
loss/accuracy for every backbone, plus accuracy and rotation comparisons. Existing
last-25-epoch flags request review, not extra fits or exclusion. Ten overlapping
splits with one initialization seed provide descriptive variability, not ten
independent confirmation trials. Shared training budgets are not separately
tuned model optima.

KTH RGB already has the same six-input OFF and SP/FLP both-ON coverage as UIUC.
No circular-only, BlurPool-only, additional representation/component cells or
new backbones are added now. This DTD block is the 180-fit primary matrix only;
no DTD component follow-up is authorized or submitted by these commands.

## Data transfer, only if DTD is not already on the cluster

The verified local archive is
`/path/to/training_data/dtd-r1.0.1.tar.gz`.
No redownload is needed. In the cluster project, check first:

```bash
ls -ld data/dtd/images data/dtd/labels
ls -lh data/dtd-r1.0.1.tar.gz
```

If neither the extracted dataset nor archive is present, run on the Mac:

```bash
scp "/path/to/training_data/dtd-r1.0.1.tar.gz" \
  USERNAME@CLUSTER_HOST:/path/to/projects/lp-specnet-thesis/data/
```

If the archive is already there, skip transfer. If the extracted dataset is
already complete, skip extraction. Preparation verifies exact image/split hashes.

## Cluster: pull, then prepare on CPU

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

Inside the CPU allocation:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-dtd-$USER"
```

Only if `data/dtd` does not exist, verify and extract the archive:

```bash
if [ ! -e data/dtd ]; then
  printf '%s\n' 'e42855a52a4950a3b59612834602aa253914755c95b0cff9ead6d07395f8e205  data/dtd-r1.0.1.tar.gz' | sha256sum -c - &&
    tar -xzf data/dtd-r1.0.1.tar.gz -C data
fi
```

If extraction or checksum verification fails, resolve that before continuing.
An existing partial dataset must be inspected, not silently merged/overwritten.

```bash
python -m lpspecnet.native_representations prepare \
  --study dtd_representations_rgb_224_v1 \
  --data-root "$PWD/data/dtd" \
  --config configs/native_dtd_224.json
exit
```

Expect **180 NEW fits, rgb, 0 reused controls**. This verifies source bytes and
official splits and freezes settings; it does not train. No other study is required.

## Cluster: submit

Back on the login node, activate the environment there as well:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
```

Recommended first batch: all 18 model/input combinations for official split 1.
These are part of the 180, not extra pilot fits. Check completion, memory and
runtime before releasing the rest; do not tune or drop cells based on scores.

```bash
LP_MAX_PARALLEL=18 bash slurm/submit_matched.sh \
  dtd_representations_rgb_224_v1 "$PWD/data/dtd" --indices 0-17
squeue -r -u "$USER" -o "%.20i %.55j %.2t %.10M %R"
```

After those complete successfully:

```bash
LP_MAX_PARALLEL=162 bash slurm/submit_matched.sh \
  dtd_representations_rgb_224_v1 "$PWD/data/dtd" --indices 18-179
```

Alternatively, if **none** have been submitted and you want all at once:

```bash
LP_MAX_PARALLEL=180 bash slurm/submit_matched.sh \
  dtd_representations_rgb_224_v1 "$PWD/data/dtd"
```

Choose the staged or full-array route; do not submit both. Concurrency is a
ceiling, not a reservation. The unchanged worker requests one whole GPU, eight
CPUs, 32 GB RAM and eight hours per fit. Sharding has not been calibrated and is
not enabled here; queue wait is possible. Full DTD GPU runtime/memory is unmeasured.

Each split contributes 18 indices, ordered LP/SqueezeNet/ResNet, with SC/SP/SLP/FC/FP/FLP
within each backbone. Logs are `runs/dtd_representations_rgb_224_v1/slurm/ARRAY_INDEX.out`
and `.err`. Check status with:

```bash
python -m lpspecnet.matched status --study dtd_representations_rgb_224_v1
```

Inspect failed/timed-out jobs before resuming only their unfinished indices with
`--indices INDEX --resume`. One `last.pt` per fit remains on the cluster.

## After completion: pack, transfer and analyze

In a CPU allocation with `texture_cnn` active:

```bash
python tools/transfer_matched.py pack --study dtd_representations_rgb_224_v1 \
  --output exports/dtd_representations_rgb_224_v1_compact.tar.gz
du -h exports/dtd_representations_rgb_224_v1_compact.tar.gz
```

Compact packing excludes checkpoints. On the Mac:

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
scp USERNAME@CLUSTER_HOST:/path/to/projects/lp-specnet-thesis/exports/dtd_representations_rgb_224_v1_compact.tar.gz incoming/
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-dtd-plots"
export MPLBACKEND=Agg
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/dtd_representations_rgb_224_v1_compact.tar.gz
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/dtd_representations_rgb_224_v1 --analysis-id v1
open results/dtd_representations_rgb_224_v1/analysis/v1
```

This study has its own results, versioned analyses, paired contrasts, native
confusion counts, convergence tables and PNG/PDF figures. Existing archives,
imports and analyses are not overwritten; use a new archive/analysis name when
needed and inspect any existing study before attempting to import again.

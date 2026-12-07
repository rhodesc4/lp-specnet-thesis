# KTH RGB: representation matrix and paired component comparison

The next bounded block is **96 new fits**. Both batches use native RGB KTH-TIPS2-b,
224×224 inputs, LP-SpecNet CNN only, SqueezeNet 1.1 and ResNet-18. All start from
scratch, use seed 42 and hold out specimen a/b/c/d. Old grayscale KTH results
remain supporting evidence; they cannot supply these RGB controls.

| Batch | Inputs | Components | New fits | Study |
|---|---|---|---:|---|
| 1 | All six representations | Both OFF | 72 | `kth_representations_rgb_224_v1` |
| 2 | Spatial ordinary polar (SP), Fourier log-polar (FLP) | Both ON | 24 | `kth_polar_components_rgb_224_v1` |

Batch 2 reuses the 24 matching controls from batch 1. Its analysis contains
48 paired cells, with no duplicated training. Complete batch 1 before preparing
batch 2: preparation checks its full result bundle, source compatibility,
learned initialization, image bytes, partitions and software versions. No
checkpoint transfer or second code update is needed between batches.

## Fixed protocol and interpretation

- 4,752 verified original RGB images, 11 classes; 3,564 train and 1,188 held-out
  images per specimen fold. No validation set or per-epoch test evaluation.
- Shared center-square crop and bilinear resize; transforms operate per RGB
  channel, spatial FFT axes only; global per-image min/max across channels.
- 300 epochs, Adam lr 1e-4 / weight decay 1e-4, cosine schedule, batch 32,
  drop incomplete training batch, FP32, fixed final checkpoint.
- No augmentation: no image rotations, flips, photometric changes or polar rolls.
- Native balanced accuracy plus the same 13 additional synthetic rotations
  (0–180° in 15° steps), worst/mean rotation accuracy and prediction consistency.
- Both ON means circular angular padding and Tri-3 BlurPool including the stem.
  The adapters follow [the UIUC component definitions](UIUC_POLAR_COMPONENTS.md).
  RGB SqueezeNet keeps its original three-channel stem tensors; ResNet retains
  both residual paths, BatchNorm and stage output sizes. No learned parameters
  are added. LP/SqueezeNet have four BlurPool modules; ResNet has eight.
- Both OFF remains the primary six-input matrix. Both ON is a declared secondary
  component comparison informed by earlier UIUC and grayscale KTH results.
  SP versus FLP changes domain and radial spacing together; the package does not
  isolate either component. Four folds share training specimens, so SD/ranges
  are descriptive, not independent confidence intervals.

The completed UIUC study found large package gains for LP-SpecNet and ResNet-18,
but much smaller gains for SqueezeNet. The bounded question here is whether that
architecture-dependent response recurs under unseen-specimen RGB evaluation.
Retain all results and convergence flags; no automatic additional sweeps.

## Cluster: pull and prepare batch 1 on CPU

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
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-kth-rgb-$USER"
python -m lpspecnet.native_representations prepare \
  --study kth_representations_rgb_224_v1 \
  --data-root "$PWD/data/KTH-TIPS2-b" \
  --config configs/native_kth_224.json
exit
```

Expect **72 NEW fits, rgb, 0 reused controls**. Preparation verifies and freezes
data/settings; it does not train. Stop on a data/runtime mismatch and resolve
its cause. Existing studies are never overwritten.

Back on the login node:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
LP_MAX_PARALLEL=72 bash slurm/submit_matched.sh \
  kth_representations_rgb_224_v1 "$PWD/data/KTH-TIPS2-b"
squeue -r -u "$USER" -o "%.20i %.55j %.2t %.10M %R"
```

This submits indices 0–71, permitting all 72 concurrently when resources allow.
Each specimen contributes 18 jobs: LP, SqueezeNet, ResNet, each in SC/SP/SLP/FC/FP/FLP
order. Each worker requests one GPU, eight CPUs, 32 GB and eight hours.
Full RGB CUDA runtime/memory remains to be measured; inspect first jobs' logs.

## After all 72 finish: prepare and submit batch 2

Keep the same code and environment. Request the CPU allocation again:

```bash
cd /path/to/projects/lp-specnet-thesis
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

Inside it:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-kth-rgb-$USER"
python -m lpspecnet.native_representations prepare \
  --study kth_polar_components_rgb_224_v1 \
  --data-root "$PWD/data/KTH-TIPS2-b" \
  --config configs/native_kth_components_224.json
exit
```

Expect **24 NEW fits, rgb, 24 reused controls**. Back on the login node with
`texture_cnn` active:

```bash
LP_MAX_PARALLEL=24 bash slurm/submit_matched.sh \
  kth_polar_components_rgb_224_v1 "$PWD/data/KTH-TIPS2-b"
squeue -r -u "$USER" -o "%.20i %.55j %.2t %.10M %R"
```

Indices 0–23: each specimen contributes six jobs, LP SP/FLP, SqueezeNet SP/FLP,
ResNet SP/FLP. Queue names start `lp_kth_representations_rgb_224_v1` or
`lp_kth_polar_components_rgb_224_v1`. Logs are in `runs/STUDY/slurm/ARRAY_INDEX.out`
and `.err`; status: `python -m lpspecnet.matched status --study STUDY`.
After inspecting a failed/expired job, resume only unfinished indices with the
submit helper's `--indices INDEX --resume`. Never resubmit completed jobs.

## Pack, transfer and analyze both studies

After completion, inside a CPU allocation with the environment active:

```bash
mkdir -p exports
for STUDY in kth_representations_rgb_224_v1 kth_polar_components_rgb_224_v1; do
  python tools/transfer_matched.py pack --study "$STUDY" \
    --output "exports/${STUDY}_compact.tar.gz" || break
  du -h "exports/${STUDY}_compact.tar.gz"
done
```

Compact exports exclude checkpoints. On the Mac:

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-kth-rgb-plots"
for STUDY in kth_representations_rgb_224_v1 kth_polar_components_rgb_224_v1; do
  scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/${STUDY}_compact.tar.gz" incoming/ || break
  "$PYTHON_BIN" tools/transfer_matched.py import \
    --archive "incoming/${STUDY}_compact.tar.gz" || break
  "$PYTHON_BIN" -m lpspecnet.matched_analysis \
    --results "results/$STUDY" --analysis-id v1 || break
done
```

Keep both complete result bundles on the Mac: component analysis validates and
reads the OFF controls from the sibling baseline study. Nothing is overwritten;
choose a new analysis ID if rendering again.

Each study saves its own `results/STUDY/analysis/v1/`: summary, per-run/aggregate
metrics, paired differences, rotation curves, convergence flags and provenance.
PNG/PDF accuracy, rotation accuracy/consistency and per-backbone convergence
figures are saved together. Convergence includes training-mode and clean
evaluation-mode training loss **and accuracy**. KTH has no validation curves.
Component figures compare OFF and ON side by side. Existing last-25-epoch
flags request review, not automatic extensions or exclusion. No latency or
edge-device measurements are part of these 96 fits.

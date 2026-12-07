# Native-color representation study

2 November update: all 486 native-color baseline cells are complete (450 new
fits plus 36 reused Outex controls). The UIUC/KTH RGB/DTD SP/FLP both-ON
follow-ups are also complete: 60/24/60 new fits, respectively. No baseline fits
remain to submit. The commands below are retained as the reproduction record;
do not rerun completed studies. Refresh the shared OFF-only overview with
`python tools/plot_representation_backbones.py --native-matrix --analysis-id v2`.
The later [EuroSAT](EUROSAT_RGB_64.md) and [CIFAR-10](CIFAR10_RGB_32.md) studies have separate guides.

Six inputs × LP-SpecNet, SqueezeNet 1.1 and ResNet-18 under one fixed recipe.
Use RGB for KTH/DTD and grayscale for original UIUC/Outex. This is a controlled
fixed-recipe comparison, not independently optimized architectures. ResNet-18 is
not a parameter-matched compact baseline. No pretrained weights, augmentation,
circular padding, BlurPool, DSP, test-selected checkpoints or automatic extra fits.

## Frozen matrix

| Dataset | Study ID | Source root under project/data | New fits | Reused |
|---|---|---|---:|---:|
| Original UIUC, grayscale | `uiuc_representations_gray_224_v1` | `UIUC_original` | 180 | 0 |
| KTH, RGB | `kth_representations_rgb_224_v1` | `KTH-TIPS2-b` | 72 | 0 |
| DTD, RGB | `dtd_representations_rgb_224_v1` | `dtd` (contains images/ and labels/) | 180 | 0 |
| Outex, grayscale | `outex_resnet18_gray_224_v1` | `Outex-TC-00010` | 18 | 36 |

Total: **450 new fits + 36 existing Outex controls = 486 cells**. The 48 old
grayscale KTH representation fits remain supporting evidence, not RGB controls.
Inputs: spatial Cartesian (SC), spatial ordinary polar (SP), spatial log-polar
(SLP), Fourier magnitude Cartesian (FC), Fourier ordinary polar (FP), Fourier
log-polar (FLP). One dataset study contains all its new backbones, with explicit
backbone/representation/color/partition/seed in each run ID.

UIUC: ten splits, 15/5/20 images/class fit/validation/test; seeds 0–9 select
partitions and 1000+split selects validation from the 20-image training pool.
Model/loader seed 42 throughout. DTD: official splits 1–10, train/val/test
40/class each; do not train on validation. KTH: hold out specimen a/b/c/d,
seed 42, 3,564 train and 1,188 test/fold. Outex: official 480/3,840 split with
seeds 42/43/44. All models/representations share source paths/order in each split.

224×224; center-square crop then bilinear resize; scratch; 300 epochs; batch 32,
drop incomplete train batch; Adam lr=1e-4 and weight decay=1e-4; cosine schedule;
FP32 deterministic settings; epoch-300 primary checkpoint. Architecture-native
normalization and dropout remain. Input stems use one or three channels and
heads match class counts. Grayscale transforms and LP/SqueezeNet constructors
reuse the earlier matched implementation directly. RGB uses per-channel spatial
FFTs, shared geometry and one global per-image min/max after transformation.
The FFT intensity decision is shared across RGB, with no Hann window/mean removal.

UIUC uses original 640×480 JPEG bytes, never the old 331×331 UIUCTex_merged copy.
The common center crop selects central 480×480 before resizing; original files
remain unchanged. The native source registry in configs/native_dataset_sources.json
freezes hashes for every audited source collection and the official DTD split files.
Preparation rejects missing, substituted or modified images; each worker rechecks
the frozen image bytes before training. Use the raw datasets, not representation
caches or old processed image collections.

DTD has 17 exact duplicate pairs. Primary scoring excludes test identities found
in train/val, then keeps the lexicographically first remaining path per identity.
Split test counts are 1870,1872,1874,1874,1873,1870,1871,1872,1870,1867.
All 47 classes remain; balanced accuracy uses actual retained denominators.
Official full-test scores are secondary, using the same predictions and zero
extra fits. Full official validation curves are diagnostic only and have known
duplicate overlap; never use them for selection. These screened primary scores
must not be presented as unqualified official benchmark scores.

## Submission order

Recommend UIUC → KTH RGB → DTD RGB → Outex ResNet-18. Dataset-by-dataset is an
operational check, not a reason to drop arms or change training from observed
test rankings. Within each dataset, jobs can run simultaneously. Start with its
first group (all three models × six representations, 18 fits) to check actual
runtime/memory and data paths; these are already part of the matrix, not extra
pilots. Continue remaining indices under the same recipe. Outex has only 18 fits.
LP_MAX_PARALLEL limits concurrent jobs, not total submitted fits. Use the cluster's
available allocation; setting it to the array size permits all jobs concurrently.

## Cluster pull and CPU preparation

Do not pull changes into a running/prepared study. Earlier studies are complete;
new preparation freezes this source version, configs, source manifests and splits.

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
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-native-prepare-$USER"

python -m lpspecnet.native_representations prepare \
  --study uiuc_representations_gray_224_v1 \
  --data-root "$PWD/data/UIUC_original" --config configs/native_uiuc_224.json
exit
```

Expect 180 new fits and grayscale originals. If verification fails, stop and fix
the data path/source; do not bypass it. No training occurs during preparation.
For later datasets substitute the study/root from the table and config
`configs/native_kth_224.json`, `native_dtd_224.json` or `native_outex_224.json`.
If DTD is only an archive, extract its verified dtd-r1.0.1.tar.gz under data/
on the CPU node; the selected root must contain images/ and labels/ directly.

Outex preparation additionally requires complete imported result bundles for
`outex_lpspecnet_representations_224_v1` and `outex_representations_224_v1` on
the cluster. It checks data identity, recipe, shared numerical source and runtime
compatibility before freezing the 36 controls. Restore a matching environment
if required; never disable checks or substitute unrelated historical scores.

## Cluster submit

On the login node, activate texture_cnn (the CPU shell's activation does not
necessarily change the parent shell). Workers also activate it independently.

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn

LP_MAX_PARALLEL=18 bash slurm/submit_matched.sh \
  uiuc_representations_gray_224_v1 "$PWD/data/UIUC_original" --indices 0-17
squeue -r -u "$USER"
```

After the first 18 finish without runtime/data errors, submit the rest:

```bash
LP_MAX_PARALLEL=24 bash slurm/submit_matched.sh \
  uiuc_representations_gray_224_v1 "$PWD/data/UIUC_original" --indices 18-179
```

Alternatively, if no UIUC jobs have started and you want the full array:

```bash
LP_MAX_PARALLEL=180 bash slurm/submit_matched.sh \
  uiuc_representations_gray_224_v1 "$PWD/data/UIUC_original"
```

These are alternatives: do not submit the full array after submitting a subset.
Later full-dataset submissions, only after each has been prepared:

```bash
LP_MAX_PARALLEL=24 bash slurm/submit_matched.sh \
  kth_representations_rgb_224_v1 "$PWD/data/KTH-TIPS2-b"
LP_MAX_PARALLEL=24 bash slurm/submit_matched.sh \
  dtd_representations_rgb_224_v1 "$PWD/data/dtd"
LP_MAX_PARALLEL=18 bash slurm/submit_matched.sh \
  outex_resnet18_gray_224_v1 "$PWD/data/Outex-TC-00010"
```

For the same first-group check on KTH/DTD use indices 0-17, followed by 18-71
or 18-179 respectively. Each worker requests one GPU, eight CPUs, 32 GB and
eight hours. Full-duration GPU timing has not been measured for this matrix;
inspect first jobs. If a run times out, inspect status/logs and explicitly resume
only unfinished indices with --resume. One last.pt retains optimizer/scheduler
and RNG state; no checkpoint per epoch is accumulated. Do not delete checkpoints
needed for later evaluation. Checkpoint storage remains on the cluster.

Logs: runs/STUDY/slurm/ARRAY_INDEX.out and .err. Job names start lp_STUDY.
`python -m lpspecnet.matched status --study STUDY` lists completion states.
Never edit/pull source during prepared jobs; source fingerprints reject drift.

## Pack, transfer and analyze

After every fit in a dataset study is complete, use a CPU allocation and activate
the environment as above. Compact packing excludes checkpoints and keeps class
predictions, curves, provenance and split/scoring definitions.

```bash
python tools/transfer_matched.py pack --study uiuc_representations_gray_224_v1 \
  --output exports/uiuc_representations_gray_224_v1_compact.tar.gz
du -h exports/uiuc_representations_gray_224_v1_compact.tar.gz
```

On the Mac:

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/uiuc_representations_gray_224_v1_compact.tar.gz" incoming/
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-native-plots"
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/uiuc_representations_gray_224_v1_compact.tar.gz
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/uiuc_representations_gray_224_v1 --analysis-id v1
open results/uiuc_representations_gray_224_v1/analysis/v1
```

Substitute other study IDs for later datasets. Outex analysis finds the two
complete sibling reference bundles on the Mac; compact results suffice.
No reference checkpoints are needed. Existing analyses/imports are never merged
or overwritten; use a new analysis ID for another rendering.

## Saved results

Each dataset has its own results/STUDY/analysis/v1/ with SUMMARY.md, aggregate and
per-run metrics, paired representation contrasts, paired backbone differences,
native confusion counts, all rotation-condition metrics and convergence flags.
figures/ has accuracy comparisons and rotation accuracy/consistency; its
convergence/ folder separates training-mode, clean eval-mode training and (for
UIUC/DTD) diagnostic validation loss/accuracy plots by backbone. Accuracy is
always percent; loss is not percent. PNG and PDF copies are saved together.

Convergence uses the existing last-25-epoch diagnostics: final clean train
accuracy below 99%, or relative tail-loss decline over 5% with mean loss >.001.
Flags request review, not more training or exclusion of unfavorable results.
Report fixed epoch-300 results and all planned arms. Repeated partitions overlap;
fold/split SD and ranges are descriptive, not independent confidence intervals.

Full original-source and protocol decisions are in
[the matrix](NATIVE_REPRESENTATION_MATRIX.md). The prior grayscale KTH component
ablation remains a completed separate study, not a reason to enable components
in this primary matrix.

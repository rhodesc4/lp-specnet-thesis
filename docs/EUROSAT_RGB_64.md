# EuroSAT RGB — native 64×64, 72 fits

Prepared 2 November 2026. This is a new domain extension, specified before any
EuroSAT training outcomes. The texture-study results remain immutable. This guide
sets up one combined study; all 72 jobs are independent and may be submitted at once.

| Setting | Fixed value |
|---|---|
| Study | `eurosat_representations_rgb_64_v1` |
| Baseline | 3 backbones × 6 representations × 3 seeds = **54 OFF fits** |
| Package | 3 backbones × SP/FLP × 3 seeds = **18 both-ON fits** |
| Models | LP-SpecNet CNN only, stock SqueezeNet 1.1, stock ResNet-18; RGB, ten classes |
| Representations | Spatial/Fourier × Cartesian/ordinary polar/log-polar |
| Size | Native RGB 64×64 → 3×64×64 representation; no initial crop or resize |
| Seeds | 42, 43, 44; one shared published split, not three data partitions |
| Training | Scratch, 300 epochs, batch 32, Adam lr 1e-4, weight decay 1e-4, cosine schedule, FP32 |
| Augmentation | None, including no rotation augmentation |
| Selection | Fixed final epoch; validation diagnostics only; no train+validation merge |
| Primary | Native held-out balanced accuracy on 5,400 images |
| Additional | Mean/worst balanced accuracy over 13 additional rotations, prediction consistency, confusion counts, paired contrasts, convergence |
| Package | Circular angular padding + BlurPool, including stem; same learned capacity/initialization within each backbone and seed |

The ON inputs are **spatial ordinary polar (SP)** and **Fourier log-polar (FLP)**.
These two representations change both domain and radial spacing. The joint
package does not identify which switch causes a gain. RGB Fourier processing is
per channel, with FFT over the two spatial axes only; one global per-image
min/max normalization follows representation conversion, as in the prior matrix.
Polar interpolation and the synthetic rotation interpolation still occur at 64×64.
The source images themselves are never enlarged or downsampled. Stock backbone
stems/strides are retained except for the already established ON package treatment.

## Source and split verification

The official [Zenodo v2 archive](https://zenodo.org/records/7711810) was downloaded
and verified locally, independently of the user's cluster copy:

- Archive `EuroSAT_RGB.zip`, 94,658,721 bytes;
  MD5 `f46e308c4d50d4bf32fedad2d3d62f3b`.
- Exactly 27,000 successfully decoded JPEGs, RGB, 64×64, ten classes.
- Image identity digest (canonical relative-path → SHA-256 map):
  `9fb9f0298982ef237bbe8e95c8fe219cc11be00091619fb54a2554056b9f1698`.
- No exact decoded-image duplicate groups in this source.
- Published split: **16,200 training / 5,400 validation / 5,400 test**.
  Filename sets are disjoint, exhaustive, and contain every class in each split.
- No exact pixel identity overlap across those splits. Primary and full published
  test masks are identical; no images are silently removed.

We reuse the split attributed by [TorchGeo's EuroSAT implementation](https://github.com/microsoft/torchgeo/blob/main/torchgeo/datasets/eurosat.py)
to [In-domain representation learning for remote sensing](https://arxiv.org/abs/1911.06721).
The lists were retrieved from the pinned TorchGeo mirror revision
`1ce6f1bfb56db63fd91b6ecc466ea67f2509774c`, independently checked against the
published SHA-256 values, and bundled as `configs/eurosat_published_splits.json`.
Their hashes, image counts and class counts are in `configs/native_dataset_sources.json`.
**This is the standard published image split, not TorchGeo's separate longitude
split.** Geographic independence and near-duplicate scene removal are not claimed.
No network download is needed during preparation or training.

Class totals: AnnualCrop 3000, Forest 3000, HerbaceousVegetation 3000, Highway 2500,
Industrial 2500, Pasture 2000, PermanentCrop 2500, Residential 3000, River 2500,
SeaLake 3000. The published split is retained exactly, rather than reshuffled or
forced to have identical class proportions.

Cluster preparation independently verifies every extracted image hash against this
source. It fails before creating the study on missing, extra, modified, corrupted,
wrong-size, wrong-color or unexpected files, or changed split membership. The data
root must directly contain the ten class folders. It also tests all six representation
shapes and actual model forward/backward compatibility, comparing OFF/ON learned
initialization and parameter counts for every backbone/seed. These use synthetic
model inputs, not fitting the research images. Training rechecks frozen data and
source identity. Do not edit or pull code after preparation while these jobs run.

## Pull, then prepare on a CPU node

On Athena's login node:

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
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-eurosat-$USER"
export EUROSAT_DATA="$PWD/data/EuroSAT/EuroSAT_RGB"

printf '%s\n' 'f46e308c4d50d4bf32fedad2d3d62f3b  data/EuroSAT/EuroSAT_RGB.zip' | md5sum -c - &&
unzip -n -q data/EuroSAT/EuroSAT_RGB.zip -d data/EuroSAT &&
python -m lpspecnet.native_representations prepare \
  --study eurosat_representations_rgb_64_v1 \
  --data-root "$EUROSAT_DATA" \
  --config configs/native_eurosat_64.json
```

The user confirmed the ZIP is at `data/EuroSAT/EuroSAT_RGB.zip` and has not
been extracted. The commands verify its official checksum, extract without
overwriting existing files, then inspect every extracted image before preparation.
The `&&` chain stops if checksum verification or extraction fails. No work runs on
the login node beyond requesting the CPU allocation. Training only needs the
extracted directory; preserve the ZIP until preparation passes.

After preparation reports verification success and **72 NEW fits**, return to the
login shell:

```bash
exit
```

## Submit all 72

Back on the login node, activate the environment in this shell too:

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export EUROSAT_DATA="$PWD/data/EuroSAT/EuroSAT_RGB"

LP_MAX_PARALLEL=72 bash slurm/submit_matched.sh \
  eurosat_representations_rgb_64_v1 "$EUROSAT_DATA"

squeue -r -u "$USER" -o "%.20i %.55j %.2t %.10M %R"
```

The worker activates `texture_cnn` itself. `72` is the concurrency ceiling;
Slurm may start fewer according to resource availability and priority. Existing
requests remain one whole GPU, eight CPUs, 32 GB, eight hours per fit. Training
uses roughly 0.8 GB for precomputed training inputs, plus validation/model/optimizer
and working memory. No claim that every GPU type will finish within eight hours:
check first-run epoch times; checkpoints support an explicit same-environment,
same-GPU-model resume. A time limit is not an incomplete-epoch result to analyze.

| Array indices | Contents |
|---|---|
| 0–17, 18–35, 36–53 | Baselines for seeds 42, 43, 44 respectively; each has LP six inputs, SqueezeNet six, ResNet six |
| 54–59, 60–65, 66–71 | Both-ON for seeds 42, 43, 44; each has LP SP/FLP, SqueezeNet SP/FLP, ResNet SP/FLP |

Logs: `runs/eurosat_representations_rgb_64_v1/slurm/ARRAYID_INDEX.out` and `.err`.
Check state without running analysis on the login node:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m lpspecnet.matched status --study eurosat_representations_rgb_64_v1
```

Only after diagnosing unfinished indices, resume those indices with the same
submit command plus `--indices INDEX_OR_RANGE --resume`. Never resubmit completed
runs, change the recipe in place, or disable source/runtime checks.

## Results, convergence and transfer

One study stays in `runs/eurosat_representations_rgb_64_v1/` and
`results/eurosat_representations_rgb_64_v1/`. Preparation provenance includes the
full frozen image/split manifest, verified source summary, model preflight and code
snapshot. Each fit saves the final checkpoint on the cluster, epoch histories,
clean training/validation diagnostics, compact test predictions and completion hashes.

After all 72 complete, use a CPU allocation and the same environment to pack:

```bash
python tools/transfer_matched.py pack \
  --study eurosat_representations_rgb_64_v1 \
  --output exports/eurosat_representations_rgb_64_v1_compact.tar.gz
```

On the Mac:

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
scp USERNAME@CLUSTER_HOST:/path/to/projects/lp-specnet-thesis/exports/eurosat_representations_rgb_64_v1_compact.tar.gz incoming/
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-eurosat-plots"
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/eurosat_representations_rgb_64_v1_compact.tar.gz
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/eurosat_representations_rgb_64_v1 --analysis-id v1
```

The pack/import routines verify completion and artifact identities and exclude
checkpoints by default. Existing studies/archives/analysis IDs cannot be overwritten.
Analysis saves:

```text
results/eurosat_representations_rgb_64_v1/analysis/v1/
  SUMMARY.md
  analysis_manifest.json
  baseline/       # 54 OFF fits, all six representations
    aggregate_metrics.csv, per_run_metrics.csv, convergence.csv, ...
    figures/accuracy_comparison.{png,pdf}
    figures/rotation_*.{png,pdf}
    figures/convergence/<backbone>__<mode>_<metric>.{png,pdf}
  components/     # 18 ON + 18 SP/FLP OFF rows reused from baseline/
    paired_component_differences.csv, paired_backbone_differences.csv, ...
    figures/accuracy_comparison.{png,pdf}
    figures/convergence/...
```

This is **72 unique fits**, not 90: the component section reuses 18 baseline rows.
Every model receives training-mode, clean-training and validation accuracy/loss
curves. Validation accuracy plots use balanced accuracy; training plots use ordinary
accuracy, with explicit labels. Flags identify low final clean-training fit and
continuing training-loss tails, prompting inspection rather than automatic epoch
extensions or exclusions. SD/bands describe three initialization seeds sharing one
test set. Dataset, resolution and split protocol differ from the texture studies;
cross-dataset differences cannot be attributed solely to image content. No new
latency, geographic-generalization or independently tuned-optimum claim is made.

# CIFAR-10 RGB — native 32×32, 72 fits

Prepared 3 November 2026, before CIFAR-10 outcomes. This extends the representation
study to everyday objects. All fits share a fixed recipe; it is not an independently
tuned CIFAR benchmark for each architecture. Existing datasets/results stay separate.

| Setting | Fixed value |
|---|---|
| Study | `cifar10_representations_rgb_32_v1` |
| Baseline | LP-SpecNet, SqueezeNet 1.1, ResNet-18 × six inputs × three seeds = 54 OFF fits |
| Package | Same three backbones × SP/FLP × three seeds = 18 both-ON fits |
| Inputs | Spatial/Fourier × Cartesian/ordinary polar/log-polar; RGB throughout |
| Size | Original 32×32 pixels → 3×32×32 representations; no initial resize/crop |
| Split | 45,000 training / 5,000 validation / unchanged official 10,000 test images |
| Class balance | Per class: 4,500 train / 500 validation / 1,000 test |
| Seeds | 42, 43, 44; one frozen split shared across all 72 fits |
| Training | Scratch, 300 epochs, batch 32, Adam LR 1e-4, weight decay 1e-4, cosine, FP32 |
| Selection | Fixed final epoch; validation is diagnostic only |
| Augmentation | None, including no rotation augmentation |
| Primary | Native official-test balanced accuracy; equals ordinary accuracy for this balanced test set |
| Secondary | Worst/mean balanced accuracy over 13 additional synthetic rotations (0:15:180), consistency, confusion counts, paired contrasts, convergence |
| ON package | Circular angular padding + BlurPool including stem, SP and FLP only |

**72 unique fits**. The component analysis reuses 18 of the baseline fits; these
are not another 18 training jobs. Every job is independent and all may be submitted
at once. SP versus FLP changes domain and radial spacing together; the six-input
baseline permits the separate domain/spacing contrasts. Both-ON measures the joint
package, not either switch's isolated effect.

## Verified source and split

The [official CIFAR source](https://www.cs.toronto.edu/~kriz/cifar.html) provides the
binary archive. The byte-identical TensorFlow mirror was downloaded locally and
matched against the official published MD5:

- Archive: `cifar-10-binary.tar.gz`, **170,052,171 bytes** (~162 MiB).
- MD5: `c32a1d4ab5d03f1284b67883e8d87530`.
- SHA-256: `c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd`.
- Six batches, each 10,000 records × 3,073 bytes; first byte is label, then
  R/G/B planes of 1,024 bytes each. Direct lossless decoding, no JPEG conversion.
- 60,000 native RGB 32×32 images; exactly 6,000 per class, valid labels 0–9.
- All batch files and class metadata are independently SHA-256 pinned in
  `configs/native_dataset_sources.json` and rechecked on the cluster.
- No exact pixel duplicates were found in the original 60,000 records. The split
  is disjoint and exhaustive by image identity and exact pixel identity.
- Per-class original-training IDs are sorted by SHA-256 of
  `lpspecnet-cifar10-validation-v1:` plus the binary batch/row identity. The first
  500 become validation; the other 4,500 are training. Membership is independent
  of model seed and platform. Test records are never considered for selection.
- Full frozen partition digest:
  `90675331ed80b5738d5f9011a9ef48c30411bea5d499d6712af2e322a7bae613`.

This is **our fixed validation holdout within the official training set**, not an
official CIFAR validation split. Training uses 45,000 rather than all 50,000 images.
All official test images remain in the primary metric. CIFAR has documented
[near-duplicate train/test contamination](https://arxiv.org/abs/1902.00423);
exact hashing does not remove that issue. This is original CIFAR-10, not ciFAIR,
and no claim of near-duplicate-clean generalization is made.

RGB Fourier processing transforms each channel over spatial axes only, using
log(1+magnitude). The existing global per-image min/max normalization follows
representation conversion. Polar conversion and test rotations involve interpolation
at 32×32; retaining native resolution does not eliminate those sampling effects.
Object rotation also changes semantic pose; these secondary stress tests are not
a statement that every object category is inherently rotation invariant.

## Model downsampling audit

Actual RGB32 forward/backward checks passed for all three backbones with OFF and
ON, across all three paired initialization seeds. All six representations produce
finite 3×32×32 tensors. OFF/ON learned weights and parameter counts match at
initialization within each backbone/seed.

| Backbone | Spatial sizes after successive reductions, OFF and ON | Learned parameters, ten classes |
|---|---|---:|
| LP-SpecNet CNN | 32 → 16 → 8 → 4 → 2 | 879,306 |
| SqueezeNet 1.1 | 32 → 15 → 7 → 3 → 1 | 727,626 |
| ResNet-18 | 32 → 16 → 8 → 4 → 2 → 1 | 11,181,642 |

ON moves stride into BlurPool, adding intermediate feature sizes. In SqueezeNet,
ON has intermediate widths 30 before the stem blur, then 13, 5, 1 before the three
pool blurs. Its last BlurPool receives a **1×1 map**: radial reflection previously
crashed. The shared BlurPool now repeats the sole value only when an axis has
length one. Larger axes keep exactly the previous padding arithmetic. Circular
angular padding remains circular. The final singleton filter cannot provide useful
spatial anti-aliasing; earlier filters can. This boundary rule is saved in provenance
and covered by regression tests, including unchanged arithmetic on larger maps.

Stock stems/pool schedules are retained. SqueezeNet reaches 1×1 before several
Fire modules, and ResNet reaches 1×1 in its final stage. They are executable, but
this is aggressive reduction for native32. We have **not** switched ResNet to a
3×3 CIFAR stem or removed SqueezeNet pooling. Representation effects should be
interpreted within each backbone; architecture rankings are conditional on these
stock layouts and the common recipe. Full module-by-module sizes are saved in
`protocol.json → model_preflight → feature_map_shapes`.

## Pull and request a CPU node

On Athena's login node:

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
export CIFAR_DATA="$PWD/data/CIFAR10/cifar-10-batches-bin"

(
  set -e
  mkdir -p data/CIFAR10
  ARCHIVE="$PWD/data/CIFAR10/cifar-10-binary.tar.gz"
  if [[ ! -f "$ARCHIVE" ]]; then
    curl -fL --retry 3 \
      https://storage.googleapis.com/mirror.tensorflow.org/www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz \
      -o "$ARCHIVE.part"
    mv "$ARCHIVE.part" "$ARCHIVE"
  fi
  printf '%s\n' 'c32a1d4ab5d03f1284b67883e8d87530  data/CIFAR10/cifar-10-binary.tar.gz' | md5sum -c -
  if [[ ! -d "$CIFAR_DATA" ]]; then
    tar --keep-old-files -xzf "$ARCHIVE" -C data/CIFAR10
  fi
  python -m lpspecnet.native_representations prepare \
    --study cifar10_representations_rgb_32_v1 \
    --data-root "$CIFAR_DATA" \
    --config configs/native_cifar10_32.json
)
```

The verified TensorFlow mirror is used because the original server was slow.
The original URL for the same archive is
`https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz`.
The commands stop on download, checksum, extraction or verification failure.
An already extracted folder is reverified, not silently overwritten. Partial
extraction must be inspected before retrying; do not bypass checks. Keep the archive
until preparation passes (~162 MiB archive + ~176 MiB extracted).

Preparation must report **60,000 images**, **45,000/5,000/10,000**, and **72 NEW fits**.
It also repeats the actual-model preflight on the cluster without training research
images. Frozen manifests, verified hashes, split membership, model geometry and
source snapshot are saved under the study's runs/results provenance. No network
is needed by the GPU workers. Do not edit or pull source after preparation while
the jobs are running.

After successful preparation, return to the login shell:

```bash
exit
```

## Submit all 72 fits

Back on the login node:

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CIFAR_DATA="$PWD/data/CIFAR10/cifar-10-batches-bin"

LP_MAX_PARALLEL=72 bash slurm/submit_matched.sh \
  cifar10_representations_rgb_32_v1 "$CIFAR_DATA"

squeue -r -u "$USER" -o "%.20i %.55j %.2t %.10M %R"
```

Workers activate `texture_cnn` themselves. `72` is the concurrency ceiling, not a
promise of simultaneous allocation. Requests remain one whole GPU, eight CPUs,
32 GB and eight hours per fit. No GPU time limit has been benchmarked for this
study; check epoch times. Precomputed training+validation input tensors total
~0.57 GiB, plus binary mappings, model/optimizer and other working memory.

| Array indices | Fits |
|---|---|
| 0–17 / 18–35 / 36–53 | OFF, seeds 42 / 43 / 44; LP six inputs, SqueezeNet six, ResNet six |
| 54–59 / 60–65 / 66–71 | Both-ON, seeds 42 / 43 / 44; LP SP/FLP, SqueezeNet SP/FLP, ResNet SP/FLP |

Logs: `runs/cifar10_representations_rgb_32_v1/slurm/ARRAYID_INDEX.{out,err}`.
Lightweight status command:

```bash
python -m lpspecnet.matched status --study cifar10_representations_rgb_32_v1
```

An interrupted fit is not a completed result. Diagnose unfinished indices, then
use the submit command with `--indices INDEX_OR_RANGE --resume` in the same
software environment and GPU model. Checkpoints contain optimizer/scheduler/RNG
state. Do not resubmit completed indices or change the recipe in place.

## Organized results and convergence

All output stays in `runs/cifar10_representations_rgb_32_v1/` and
`results/cifar10_representations_rgb_32_v1/`. The established pack/import workflow
verifies all 72 completion records and excludes checkpoints by default. After
transfer, the normal matched analysis produces:

```text
results/cifar10_representations_rgb_32_v1/analysis/v1/
  SUMMARY.md
  analysis_manifest.json
  baseline/       # 54 OFF fits, six representations × three backbones
  components/     # 18 ON fits compared with 18 reused OFF rows
```

Both sections contain native/rotation accuracy figures, paired contrasts, confusion
or transformation summaries as applicable, per-run/aggregate CSVs and convergence
reports. Each backbone gets training-mode, clean-training and validation loss and
accuracy plots. Validation accuracy is labeled balanced accuracy. Flags identify
low training fit or a continuing training-loss tail; they do not automatically
extend training, exclude runs or choose checkpoints. Three seed SDs are descriptive,
not three independent test populations. Cross-dataset differences also involve
resolution and split protocol, not just dataset content.

Use a CPU allocation with `texture_cnn` for packing when all 72 complete:

```bash
python tools/transfer_matched.py pack \
  --study cifar10_representations_rgb_32_v1 \
  --output exports/cifar10_representations_rgb_32_v1_compact.tar.gz
```

On the Mac, after completion:

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
scp USERNAME@CLUSTER_HOST:/path/to/projects/lp-specnet-thesis/exports/cifar10_representations_rgb_32_v1_compact.tar.gz incoming/
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-cifar-plots"
"$PYTHON_BIN" tools/transfer_matched.py import --archive incoming/cifar10_representations_rgb_32_v1_compact.tar.gz
"$PYTHON_BIN" -m lpspecnet.matched_analysis --results results/cifar10_representations_rgb_32_v1 --analysis-id v1
```

No old experiment or analysis folder is overwritten. A single combined six-dataset
manuscript plot will be updated after real CIFAR results are reviewed.

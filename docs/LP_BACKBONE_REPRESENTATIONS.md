# Six representations: LP-SpecNet backbone versus completed SqueezeNet controls

**42 NEW LP-SpecNet fits; do not rerun the 42 completed SqueezeNet fits.**

| Dataset | New study | Completed SqueezeNet reference | New fits |
|---|---|---|---:|
| Outex | `outex_lpspecnet_representations_224_v1` | `outex_representations_224_v1` | 18: six inputs × seeds 42/43/44 |
| KTH | `kth_lpspecnet_representations_224_v1` | `kth_representations_224_v1` | 24: six inputs × folds a–d, seed 42 |

Both backbones have **circular padding OFF and BlurPool OFF**, including the
stem. LP-SpecNet uses the existing CNN-only model, with its residual blocks,
BatchNorm, dropout and classifier retained. No DSP branch, fusion, pretrained
weights, inference optimizations or training augmentation. The representation
is applied outside the network; FLP means an input, not the backbone's name.

| ID | Input representation |
|---|---|
| SC | Spatial Cartesian |
| SP | Spatial ordinary polar |
| SLP | Spatial log-polar |
| FC | Fourier magnitude Cartesian |
| FP | Fourier magnitude ordinary polar |
| FLP | Fourier magnitude log-polar |

Use the exact transforms documented in [SIX_REPRESENTATIONS.md](SIX_REPRESENTATIONS.md).
Every new config equals the corresponding SqueezeNet config except the
experiment identifier: 224×224 one-channel input, 300 epochs, Adam LR 0.0001,
weight decay 0.0001, cosine schedule, batch 32, FP32, final checkpoint only.
No rotations, flips, translations or rolls during training. Native held-out
balanced accuracy is primary; the 13 additional synthetic rotations from
0–180° every 15° (zero translation) are secondary. Polar zero-roll is a sanity
check. Outex native test images already contain acquired rotations.

Preparation verifies the complete SqueezeNet reference, equal raw-image
manifest (bytes, order, labels, splits), config, and shared numerical source
against its archived snapshot. It freezes a compact-stable reference identity.
Training refuses different software/device settings; GPU model differences
are recorded rather than prohibited. Initialization is matched across the six
representations **within each backbone/seed**, not across unlike networks.
The independent loader RNG pairs batch order across backbones. Native
architecture-specific normalization/dropout remain different by design.

References must remain in `results/<reference>/` on both cluster and Mac.
Checkpoints are not needed for reference validation or analysis. Existing
studies, summaries and analyses stay untouched. If a compatibility guard
fails, inspect the mismatch rather than bypassing it or rerunning controls.

## Cluster: pull and prepare on a CPU allocation

From the login node:

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

Inside that allocation, activate the same environment used for SqueezeNet:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-prepare-$USER"

python -m lpspecnet.matched prepare \
  --study outex_lpspecnet_representations_224_v1 \
  --data-root "$PWD/data/Outex-TC-00010" \
  --config configs/matched_outex_lpspecnet_representations_224.json

python -m lpspecnet.matched prepare \
  --study kth_lpspecnet_representations_224_v1 \
  --data-root "$PWD/data/KTH-TIPS2-b" \
  --config configs/matched_kth_lpspecnet_representations_224.json
```

Expect **18** and **24** new jobs, respectively. This hashes raw images,
validates saved controls and freezes the new studies; it does not train.
After both preparations succeed, leave the allocation:

```bash
exit
```

## Cluster login node: submit all 42 new fits

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn

LP_MAX_PARALLEL=18 bash slurm/submit_matched.sh \
  outex_lpspecnet_representations_224_v1 "$PWD/data/Outex-TC-00010"
LP_MAX_PARALLEL=24 bash slurm/submit_matched.sh \
  kth_lpspecnet_representations_224_v1 "$PWD/data/KTH-TIPS2-b"
squeue -r -u "$USER"
```

These are two independent arrays; all 42 jobs are eligible concurrently,
subject to scheduling. Existing Slurm workers request 1 GPU, 8 CPUs, 32 GB,
8 hours per fit and activate `texture_cnn` themselves. No new Slurm script is
needed. Each six-index group is SC, SP, SLP, FC, FP, FLP; Outex groups are seeds
42/43/44 and KTH groups are folds a/b/c/d. Do not pull/edit source between
preparation and completion. Submit each study once. Use `--dry-run` to preview;
inspect stopped, unfinished jobs before using `--resume --indices N`.

## After completion: compact pack on a CPU node

Request the CPU allocation and activate the environment as in step 2, then:

```bash
python tools/transfer_matched.py pack --study outex_lpspecnet_representations_224_v1 \
  --output exports/outex_lpspecnet_representations_224_v1_compact.tar.gz
python tools/transfer_matched.py pack --study kth_lpspecnet_representations_224_v1 \
  --output exports/kth_lpspecnet_representations_224_v1_compact.tar.gz
du -h exports/*lpspecnet_representations_224_v1_compact.tar.gz
exit
```

The default compact export includes predictions, histories and provenance,
**not checkpoints**. No need to transfer the old SqueezeNet studies again.

## Mac: download, import and analyze against existing controls

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

for DATASET in outex kth; do
  STUDY="${DATASET}_lpspecnet_representations_224_v1"
  REFERENCE="${DATASET}_representations_224_v1"
  scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/${STUDY}_compact.tar.gz" incoming/ || break
  "$PYTHON_BIN" tools/transfer_matched.py import \
    --archive "incoming/${STUDY}_compact.tar.gz" || break
  "$PYTHON_BIN" -m lpspecnet.matched_analysis \
    --results "results/$STUDY" --reference-results "results/$REFERENCE" \
    --analysis-id v1 || break
done
```

Each dataset retains its own `runs/<study>/` and `results/<study>/` structure.
`analysis/v1/` contains the LP-SpecNet-only table, representation contrasts,
confusion matrices and six plot pairs, all explicitly labeled LP-SpecNet.
`analysis/v1/backbone_comparison/` contains the combined summary, per-run and
aggregate metrics, paired LP-minus-SqueezeNet differences for every input,
convergence records for both models and provenance linking the reused controls.
Its `figures/` contains seven PNG/PDF pairs: native/worst accuracy comparison,
rotation accuracy, rotation consistency, and four convergence figures. Both
backbones are labeled on every comparison plot; reused controls are identified.

Convergence flags retain the existing thresholds: final clean training accuracy
below 99%, or >5% fitted tail-loss decline with mean loss >0.001 over 25 epochs.
Flags qualify interpretation; they do not automatically trigger extra training.
There are no per-epoch test curves or test-selected checkpoints. Existing
analyses cannot be overwritten; use a new analysis ID for reanalysis.

This is a fixed-recipe backbone comparison informed by previously inspected
results, not an independent confirmation or each model's tuned maximum. Outex
uses three seeds on one official test set; KTH uses four overlapping specimen
folds and one seed. SD/ranges are descriptive, not population confidence
intervals. Historical enhanced LP-SpecNet configurations are not pooled here.
No new latency test, component sweep, extra seeds, or training extension.

## Combined overview on the Mac

After importing both datasets and keeping their SqueezeNet references locally:

```bash
python tools/plot_representation_backbones.py --analysis-id v1
```

This validates all four studies and the frozen comparison contracts, then saves
`backbone_overview.png`, its PDF, per-run and aggregate CSV tables, and a source
manifest under `results/comparisons/six_representations_backbones_224/v1/`.
The four panels compare native and worst-rotation balanced accuracy for both
backbones on both datasets. Error bars are descriptive seed/fold SD. Existing
output is protected; choose `v2` for another rendering. No checkpoints, training,
or cluster access are needed. The original convergence figures remain under
each dataset's `analysis/v1/backbone_comparison/figures/`.

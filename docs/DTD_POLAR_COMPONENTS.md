# DTD RGB: SP/FLP circular-padding + BlurPool comparison

Completed and reviewed 2 November 2026: all 60 new fits, paired with 60 OFF controls.
The commands below preserve the 1 November setup and reproduction workflow; do not rerun completed jobs.
This is an exploratory package comparison, not an independent confirmation or
an isolated test of either component. Improvement is a hypothesis, not a prerequisite
for reporting the results.

| Setting | Fixed value |
|---|---|
| New study | `dtd_polar_components_rgb_224_v1` |
| Frozen controls | `dtd_representations_rgb_224_v1` (60 selected SP/FLP runs) |
| New fits | 3 backbones × 2 representations × 10 official splits = **60** |
| Models | LP-SpecNet CNN only, SqueezeNet 1.1, ResNet-18 |
| Inputs | Spatial ordinary polar (SP), Fourier magnitude log-polar (FLP) |
| Components | Circular angular padding ON; BlurPool ON, including stem |
| Source / size | Verified official DTD; RGB; 224×224 |
| Training | Scratch, seed 42, 300 epochs, Adam 1e-4, weight decay 1e-4, cosine, batch 32, FP32 |
| Augmentation | None, including no rotation augmentation |
| Partitions | Official splits 1–10; 1,880 train / 1,880 validation / 1,880 test |
| Selection | Fixed final epoch 300; validation diagnostic only; no train+validation merge |
| Primary evaluation | Native balanced accuracy on frozen duplicate-screened test masks |
| Additional reporting | Worst/mean over 13 synthetic rotations, full official native accuracy, paired differences and convergence |

Reuse the same RGB adaptations as KTH. Circular padding wraps angular rows,
not radius; BlurPool filters both residual paths at ResNet stage transitions.
Preparation checks learned parameter counts/initialization, source compatibility,
software, identical image manifest and partitions against the completed baseline.
No baseline retraining or checkpoint transfer is needed. Keep the baseline
results on both cluster and Mac; ON analysis requires the frozen OFF controls.

Primary masks keep 1,867–1,874 test images per split after excluding exact pixel
identities present in train/validation and repeated test identities. Full official
native scores are secondary, from the same predictions. Validation retains known
exact-duplicate overlap and cannot select checkpoints. Ten overlapping partitions
with one paired seed do not supply ten independent datasets or initialization trials.

## Pull and prepare on a CPU node

On the cluster login node:

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

Once the CPU allocation starts:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-dtd-components-$USER"

python -m lpspecnet.native_representations prepare \
  --study dtd_polar_components_rgb_224_v1 \
  --data-root "$PWD/data/dtd" \
  --config configs/native_dtd_components_224.json
```

Preparation reads and hashes data, validates all baseline results, and freezes 60
new jobs; it does not train. If it reports a missing baseline, source mismatch or
runtime mismatch, resolve that error before submission. Never disable the checks.
After successful preparation:

```bash
exit
```

## Submit all 60

Back on the login node (the CPU shell's activation does not activate this shell):

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn

LP_MAX_PARALLEL=60 bash slurm/submit_matched.sh \
  dtd_polar_components_rgb_224_v1 "$PWD/data/dtd"

squeue -r -u "$USER" -o "%.20i %.55j %.2t %.10M %R"
```

The existing worker activates its own environment. Array indices 0–59: six
jobs per split, LP SP/FLP, SqueezeNet SP/FLP, ResNet SP/FLP. `60` is the concurrency
ceiling, not a reservation. Resources remain one whole GPU, eight CPUs, 32 GB and
eight hours per fit; no sharding or new timing assumption. Logs:
`runs/dtd_polar_components_rgb_224_v1/slurm/ARRAY_INDEX.out` and `.err`.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m lpspecnet.matched status --study dtd_polar_components_rgb_224_v1
```

Inspect any failed jobs, then resume only their unfinished indices with
`--indices INDEX --resume`; do not resubmit completed runs.

## Pack after all 60 complete

Obtain a CPU allocation as above and activate `texture_cnn`, then:

```bash
python tools/transfer_matched.py pack \
  --study dtd_polar_components_rgb_224_v1 \
  --output exports/dtd_polar_components_rgb_224_v1_compact.tar.gz \
  && du -h exports/dtd_polar_components_rgb_224_v1_compact.tar.gz
```

This validates completion and exports compact predictions, histories and provenance;
checkpoints remain on the cluster. The baseline is already imported on the Mac.

On the Mac, download first, then import and analyze:

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
scp USERNAME@CLUSTER_HOST:/path/to/projects/lp-specnet-thesis/exports/dtd_polar_components_rgb_224_v1_compact.tar.gz incoming/
```

```bash
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-dtd-component-plots"
export MPLBACKEND=Agg
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/dtd_polar_components_rgb_224_v1_compact.tar.gz
```

After successful import:

```bash
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/dtd_polar_components_rgb_224_v1 --analysis-id v1 \
  && open results/dtd_polar_components_rgb_224_v1/analysis/v1
```

Analysis compares **120 fits (60 reused OFF + 60 new ON)**. It saves accuracy
comparisons, paired package effects, native/rotation scores, official native
scores, rotation curves, and training/clean-training/validation accuracy and loss
plots for every backbone. Convergence flags prompt review, never automatic
extensions, exclusions or checkpoint selection. Archives, imports and analysis
IDs refuse overwrite. Keep existing outputs and inspect conflicts before retrying.

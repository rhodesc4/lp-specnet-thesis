# UIUC spatial ordinary polar / Fourier log-polar component follow-up

Exactly **60 new fits**: 3 backbones × 2 representations × 10 UIUC splits, with
circular angular padding AND BlurPool enabled. Reuse the 60 matching OFF runs
from the complete `uiuc_representations_gray_224_v1` study. The comparison has
120 cells; no OFF models are retrained. This is an exploratory follow-up chosen
after the bare-backbone UIUC and earlier KTH results were inspected.

| Setting | Fixed value |
|---|---|
| Study | `uiuc_polar_components_gray_224_v1` |
| Config | `configs/native_uiuc_components_224.json` |
| Inputs | Spatial ordinary polar (SP), Fourier log-polar (FLP) |
| Backbones | LP-SpecNet CNN only, SqueezeNet 1.1, ResNet-18 |
| Dataset | Author-hosted original UIUC: 1,000 grayscale 640×480 images, 25 classes |
| Geometry | Same center 480×480 crop and bilinear resize to 224×224; one channel |
| Partitions | Identical ten frozen splits; 375 fit / 125 validation / 500 test |
| Initialization | Seed 42; exactly the same initialized learned tensors as the corresponding OFF backbone |
| Training | Scratch, 300 epochs, batch 32, drop incomplete batch, Adam lr 1e-4 / weight decay 1e-4, cosine schedule, FP32 |
| Augmentation | None: no rotations, flips, photometric transforms or representation rolls |
| Selection | Fixed epoch 300; validation curves are diagnostic only |
| Evaluation | Native balanced accuracy, same 13 additional synthetic rotations, worst/mean rotation and prediction consistency |

## Component definitions

Use the existing LP-SpecNet and SqueezeNet implementations from the previous
component studies: Tri-3 BlurPool at all four reductions, including the stem;
wrap angular rows at padded convolutions and BlurPool, never the radial columns.
SqueezeNet's originally unpadded stem and max-pool operators stay unpadded.

ResNet-18 retains its stock learned tensors, BatchNorm, residual connections,
classifier and output feature sizes. Its both-ON adapter:

- Replaces stride-two stem convolution with stride-one convolution, BN/ReLU,
  then Tri-3 BlurPool.
- Runs the stem max-pool at stride one, followed by BlurPool. Its angular padding
  wraps; radial padding retains the stock negative-infinity max-pool boundary.
- At layer2/3/4 transitions, runs the main branch conv1 at stride one, then
  BN/ReLU, then BlurPool before conv2. The projection branch applies BlurPool
  before its now-stride-one 1×1 convolution and BN.
- Wraps angular padding on the stem 7×7 and residual 3×3 convolutions; radial
  convolution padding remains zero. Every BlurPool reflects radially.

ResNet thus has five spatial reductions and eight BlurPool modules (both paths
at three residual transitions). LP/SqueezeNet have four reductions. Their native
architecture differences remain; this is not equal-depth or equal-parameter
matching. No learned parameters or pretrained weights are added.

The package combines filtering, subsampling and angular boundary changes. It
cannot identify either switch's separate effect. SP versus FLP changes domain
and radial spacing together, not Fourier alone. Preserve negative results and
convergence flags; no automatic extensions or checkpoint selection.

## Cluster: pull and prepare on CPU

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
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-uiuc-components-$USER"

python -m lpspecnet.native_representations prepare \
  --study uiuc_polar_components_gray_224_v1 \
  --data-root "$PWD/data/UIUC_original" \
  --config configs/native_uiuc_components_224.json
exit
```

Preparation must report **60 NEW fits and 60 reused controls**. It requires the
complete previous UIUC result bundle on the cluster, verifies original image
bytes/splits/recipe, checks the reference source snapshot, freezes control
identities, compares software versions, and checks the new initialized learned
parameters against the old runs. Use the same environment as the completed
UIUC study; do not update packages or bypass compatibility failures. No benchmark
training occurs during preparation. Reference checkpoints are not needed.

## Cluster: submit all 60

Back on the login node (activate there too if needed):

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn

LP_MAX_PARALLEL=60 bash slurm/submit_matched.sh \
  uiuc_polar_components_gray_224_v1 "$PWD/data/UIUC_original"
squeue -r -u "$USER"
```

Indices 0–59: each split contributes six fits, ordered LP SP/FLP, SqueezeNet
SP/FLP, ResNet SP/FLP. Slurm may queue jobs until GPUs are available. Each fit
requests one GPU, eight CPUs, 32 GB and eight hours. Both-ON models do more work
than the bare models; actual CUDA runtime/memory remains to be measured.

Logs: `runs/uiuc_polar_components_gray_224_v1/slurm/ARRAY_INDEX.out` and `.err`.
Job names start `lp_uiuc_polar_components_gray_224_v1` (queue views may truncate).
The existing status command works:

```bash
python -m lpspecnet.matched status --study uiuc_polar_components_gray_224_v1
```

If a task fails or times out, inspect the log before using the submit helper's
`--indices INDEX --resume` for that unfinished task. Completed runs are immutable.
One resumable last.pt per run stays on the cluster. No new sweep is launched by
convergence flags.

## Pack on cluster, transfer to Mac, analyze

Once all 60 finish, request a CPU allocation and activate the environment as
above, then:

```bash
mkdir -p exports
python tools/transfer_matched.py pack --study uiuc_polar_components_gray_224_v1 \
  --output exports/uiuc_polar_components_gray_224_v1_compact.tar.gz
du -h exports/uiuc_polar_components_gray_224_v1_compact.tar.gz
```

The default compact pack excludes checkpoints. On the Mac:

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/uiuc_polar_components_gray_224_v1_compact.tar.gz" incoming/
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-uiuc-components-plots"
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/uiuc_polar_components_gray_224_v1_compact.tar.gz
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/uiuc_polar_components_gray_224_v1 --analysis-id v1
open results/uiuc_polar_components_gray_224_v1/analysis/v1
```

Keep the complete prior `results/uiuc_representations_gray_224_v1` bundle on the
Mac. Analysis verifies it still matches the frozen controls, then combines
60 OFF + 60 ON cells without copying or changing the earlier study.

Saved outputs: SUMMARY.md; per-run and aggregate metrics; paired package gains,
FLP-minus-SP contrasts and their interaction; paired backbone differences;
rotation metrics; convergence flags; and PNG/PDF accuracy and rotation figures.
`figures/convergence/` has training-mode, clean eval-mode training and diagnostic
validation loss/accuracy plots for every backbone, with OFF and ON side by side.
Accuracy is percent; validation accuracy is balanced. No per-epoch test curves.

Flags retain the existing last-25-epoch rules (clean training accuracy <99%, or
relative loss decline >5% with mean loss >.001). They are review prompts, not
proof of optimality or instructions to retrain. Ten overlapping splits and a
single paired initialization seed support descriptive SD/ranges, not independent
confidence intervals. Hardware allocations are recorded; this is not a latency
benchmark or Jetson measurement.

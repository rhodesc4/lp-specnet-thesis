# Eight KTH Fourier log-polar component-ablation fits

Study: `kth_flp_ablation_224_v1`. **LP-SpecNet only**, Fourier magnitude
log-polar at 224×224. Four specimen folds A–D, seed 42, 300 epochs, Adam
LR 0.0001, weight decay 0.0001, batch 32, cosine schedule, FP32, scratch
initialization and final checkpoint. **No augmentation**: no rotations, flips,
translations, crops beyond the fixed preprocessing, or other random transforms.
No DSP, pretraining, automatic extensions, new datasets or SqueezeNet fits.

| Circular padding | BlurPool | Fits | Array indices |
|---|---|---|---|
| OFF | OFF | Four frozen controls | — |
| ON | OFF | **Four new** | 0–3: folds A–D |
| OFF | ON | **Four new** | 4–7: folds A–D |
| ON | ON | Four frozen controls | — |

The existing network implementation is reused. Circular padding wraps only the
angular axis at padded convolutions and any BlurPool filters; radius never wraps.
With circular padding off, convolutions zero-pad and BlurPool reflects. BlurPool
uses the existing Tri-3 treatment before all four subsamplings, including stem.
Thus this tests the implemented component treatments, not an abstract padding-
or-filter-only operation independent of downsampling and boundaries.

Required complete result bundles on **both cluster and Mac**:

- `results/kth_lpspecnet_representations_224_v1/`: selects four bare FLP runs.
- `results/kth_flp_components_224_v1/`: selects four enhanced FLP runs.

Keep the whole bundles: their loaders validate every run before selecting the
controls. Compact results suffice; reference checkpoints are not required.
Preparation freezes identities, data bytes/order/labels/splits, training and
evaluation settings, learned initialization/parameter count, and runtime versions.
Archived numerical source must match; only explicitly allowed registration,
validation-guard and reporting changes are accepted. GPU models may differ and
are recorded. Do not bypass a mismatch or automatically retrain references.

## Cluster: pull, then prepare on a CPU allocation

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

**Inside the CPU allocation**, activate the same environment used for the
reference studies. Preparation hashes data and validates controls; it does not train.

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-prepare-$USER"

python -m lpspecnet.matched prepare \
  --study kth_flp_ablation_224_v1 \
  --data-root "$PWD/data/KTH-TIPS2-b" \
  --config configs/matched_kth_flp_ablation_224.json
```

Expect **8 frozen controls and EIGHT new fits**. After successful preparation:

```bash
exit
```

## Cluster login node: submit all eight

Submission is lightweight; training runs on the allocated GPU nodes. The worker
loads/activates `texture_cnn` itself. Maximum concurrency 8 does not guarantee
immediate scheduling of all jobs.

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
LP_MAX_PARALLEL=8 bash slurm/submit_matched.sh \
  kth_flp_ablation_224_v1 "$PWD/data/KTH-TIPS2-b"
squeue -r -u "$USER"
```

Logs: `runs/kth_flp_ablation_224_v1/slurm/<array>_<index>.out` and `.err`.
Job name: `lp_kth_flp_ablation_224_v1` (squeue may truncate it).
The existing worker requests one GPU, eight CPUs, 32 GB and eight hours per fit.
Do not edit or pull source during training; the frozen source check will reject
changes. Results and checkpoints stay under this study's separate directories.

## Cluster: pack completed results on a CPU node

Enter a CPU allocation and activate the environment as in step 2, then:

```bash
python tools/transfer_matched.py pack \
  --study kth_flp_ablation_224_v1 \
  --output exports/kth_flp_ablation_224_v1_compact.tar.gz
du -h exports/kth_flp_ablation_224_v1_compact.tar.gz
```

All eight runs must be complete. Compact packing excludes checkpoints and keeps
class predictions, histories, settings and provenance. After success, `exit`.

## Mac: download, import, then analyze

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/kth_flp_ablation_224_v1_compact.tar.gz" incoming/

PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-plots"
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/kth_flp_ablation_224_v1_compact.tar.gz
```

Only after import succeeds:

```bash
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/kth_flp_ablation_224_v1 --analysis-id v1
open results/kth_flp_ablation_224_v1/analysis/v1
```

No `--reference-results` argument: the two sibling bundles are found and checked
automatically. Existing analyses are never overwritten; use `v2` for another render.

## What the analysis answers

The primary endpoint is native balanced accuracy. Report circular gain with
BlurPool OFF and ON, and BlurPool gain with circular padding OFF and ON, paired
within fold. Interaction is `both − circular_only − blur_only + neither`.
A positive interaction means the joint gain exceeds the sum of separate gains
on this percentage-point scale; it does not establish a physical mechanism.
Worst-rotation and mean-rotation effects are secondary. Worst rotation is the
minimum across 13 synthetic angles per run, then averaged across folds.

`analysis/v1/` contains a summary; 16 per-run rows; 12 aggregate rows; 24 paired
contrast rows; transformation metrics; convergence checks; and source/reference
provenance. Eight PNG/PDF plot pairs cover accuracy, per-fold accuracy, component
effects, rotation accuracy/consistency, training loss/accuracy and clean eval-mode
training loss/accuracy. Both frozen and new runs appear in convergence reports.
Accuracy axes are percentages. Clean eval-mode training curves are **not** held-
out validation or test curves. Review final fit and the final 25 epochs; flags
never trigger automatic training extensions or checkpoint selection.

This is an exploratory follow-up on inspected KTH results: one seed and four
folds with overlapping training specimens. SD and fold ranges are descriptive,
not population confidence intervals. No generalization or latency claim is made.
Finish these eight fits regardless of their outcome before broadening the study.

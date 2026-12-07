# Four KTH SqueezeNet Fourier log-polar fits

**Exactly four new fits, all SqueezeNet 1.1. No new LP-SpecNet training.**
Study: `kth_squeezenet_flp_components_224_v1`.

Four held-out specimen folds A–D, seed 42, Fourier magnitude log-polar at
224×224, circular angular padding and Tri-3 BlurPool including the stem.
Use the existing SqueezeNet treatment: native Fire blocks, dropout/classifier,
one-channel scratch stem, and unpadded stem/max-pools kept unpadded. This
matches the earlier SqueezeNet component implementation; it does not force
LP-SpecNet's architecture or BatchNorm onto SqueezeNet.

300 epochs, Adam LR 0.0001, weight decay 0.0001, batch 32, cosine decay, FP32,
fixed final checkpoint. **No training augmentation of any kind**, pretraining,
DSP, new hyperparameter search or automatic extension.

## Completed controls and question

| Input/component cell | LP-SpecNet | SqueezeNet |
|---|---|---|
| Spatial ordinary polar, both OFF | Reuse four folds | Reuse four folds |
| Spatial ordinary polar, both ON | Reuse four folds | Reuse four folds |
| Fourier log-polar, both OFF | Reuse four folds | Reuse four folds |
| Fourier log-polar, both ON | Reuse four folds | **Four NEW folds** |

**28 reused runs + four new runs = the complete 32-run comparison.** Keep these
four complete result bundles on both cluster and Mac; checkpoints are unnecessary:

- `results/kth_representations_224_v1/`
- `results/kth_lpspecnet_representations_224_v1/`
- `results/kth_blurpool_224_v1/`
- `results/kth_flp_components_224_v1/`

Preparation validates full bundles before selecting the relevant controls. It
freezes reference identities, data bytes/order/labels, settings, learned
initialization within each backbone, parameter counts and software/runtime.
Shared numerical source is checked against the archived snapshots. The known
ordinary-polar naming migration is checked explicitly; numerical changes are
not silently accepted. Unlike backbones do not share initial tensors or equal
parameter counts. GPU-model differences are recorded.

Primary: paired **LP-SpecNet minus SqueezeNet native balanced accuracy on FLP
with both components ON**. Secondary: worst added-rotation accuracy, rotation
curves/consistency and component-package effects for each backbone. This is a
fixed-recipe comparison informed by inspected KTH results, not independently
tuned optima or untouched confirmation. Components change jointly; SP versus
FLP changes domain and radial spacing. Stop after these four fits regardless of
outcome; there is no automatic training follow-up.

## Cluster: pull and enter a CPU allocation

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

**Inside the CPU allocation**, activate the same environment as the completed
KTH runs and prepare:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-prepare-$USER"

python -m lpspecnet.matched prepare \
  --study kth_squeezenet_flp_components_224_v1 \
  --data-root "$PWD/data/KTH-TIPS2-b" \
  --config configs/matched_kth_squeezenet_flp_224.json
```

Expect **28 frozen controls and FOUR new SqueezeNet fits**. This hashes and
validates data/results; it does not train. It refuses an existing study or
mismatched references/environment. Diagnose a failure rather than bypassing it
or silently rerunning controls. After successful preparation:

```bash
exit
```

## Cluster login node: submit all four together

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn

LP_MAX_PARALLEL=4 bash slurm/submit_matched.sh \
  kth_squeezenet_flp_components_224_v1 "$PWD/data/KTH-TIPS2-b"
squeue -r -u "$USER"
```

One four-job array, **0=A, 1=B, 2=C, 3=D**. Each fit requests one GPU, eight
CPUs, 32 GB and eight hours. The worker activates `texture_cnn` itself. Its job
name is `lp_kth_squeezenet_flp_components_224_v1`; squeue may truncate it.
Logs are `runs/kth_squeezenet_flp_components_224_v1/slurm/<array-id>_<index>.out`
and `.err`. All four are eligible concurrently, subject to scheduling.

Use `--dry-run` to preview. Submit once; inspect incomplete jobs before using
`--resume --indices ...`. Do not edit or pull frozen source during training.

## After all four finish: compact pack on a CPU node

Enter a CPU allocation and activate the environment as in step 2, then:

```bash
python tools/transfer_matched.py pack \
  --study kth_squeezenet_flp_components_224_v1 \
  --output exports/kth_squeezenet_flp_components_224_v1_compact.tar.gz
du -h exports/kth_squeezenet_flp_components_224_v1_compact.tar.gz
exit
```

Only the four new runs are exported. Default compact packing retains predictions,
histories and provenance; **checkpoints are excluded**. Keep old reference
bundles in place; they do not need repacking or retransferring.

## Mac: download, import and analyze

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-plots"

scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/kth_squeezenet_flp_components_224_v1_compact.tar.gz" incoming/
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/kth_squeezenet_flp_components_224_v1_compact.tar.gz
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/kth_squeezenet_flp_components_224_v1 --analysis-id v1
```

Run each step after the previous one succeeds. The analysis automatically finds
all four reference studies alongside the new study; no `--reference-results`
argument is needed. Missing or altered controls fail validation. Existing
studies and analyses are unchanged; use a new analysis ID for another rendering.

## Outputs and convergence

Everything new lives under `runs/kth_squeezenet_flp_components_224_v1/` and
`results/kth_squeezenet_flp_components_224_v1/`. The latter's `analysis/v1/` holds:

- `SUMMARY.md`, 32-run metrics, 24 aggregate metric rows and provenance linking
  all new/reused inputs.
- `backbone_differences.csv`: LP minus SQ for each of four cells × four folds;
  the four primary both-on FLP rows are explicitly marked.
- `component_differences.csv`: input contrasts and component-package effects
  within each backbone, reusing the established paired calculation.
- `transformation_metrics.csv` and `convergence.csv` for all 32 runs.
- Eight PNG/PDF figure pairs: accuracy comparison, primary fold accuracy,
  rotation accuracy, prediction consistency, and four convergence figures.
  Convergence panels label both backbone and input/component cell. Training
  mode and clean evaluation-mode training are separate; accuracy uses percent.

Clean training evaluation is **not a validation or test set**. Existing flags
review final clean training accuracy below 99%, or residual fitted loss decline
above 5% with mean loss above 0.001 over the last 25 epochs. Flags do not select
an earlier checkpoint, extend training or authorize another search. There are
no per-epoch held-out curves. Worst rotation is the minimum over angles per run,
then averaged. Fold SD and ranges are descriptive; one seed and overlapping
training folds do not establish population significance. No latency is measured.

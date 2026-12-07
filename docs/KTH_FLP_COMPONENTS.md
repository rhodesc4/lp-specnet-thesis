# Four KTH Fourier log-polar fits: complete the component-package comparison

**Exactly four new LP-SpecNet fits; no SqueezeNet training in this round.**
Study: `kth_flp_components_224_v1`. Input: Fourier magnitude log-polar, 224×224.
Circular angular padding and existing Tri-3 BlurPool (including stem) are ON.
Four specimen folds A–D, seed 42, 300 epochs, Adam LR 0.0001, weight decay
0.0001, batch 32, cosine schedule, FP32 and final checkpoint. No rotations,
flips, translations, other training augmentation, DSP or pretrained weights.

| LP input | Both OFF | Circular padding + BlurPool ON |
|---|---|---|
| Spatial ordinary polar | Four reused folds | Four reused folds |
| Fourier log-polar | Four reused folds | **Four NEW folds** |

Required completed reference directories, on both cluster and Mac:

- `results/kth_lpspecnet_representations_224_v1/`: eight selected bare LP runs.
- `results/kth_blurpool_224_v1/`: four selected enhanced spatial-polar LP runs.

Keep the complete reference bundles; the loader validates all their runs before
selecting these 12 controls. Compact bundles suffice; checkpoints are not needed.
Preparation freezes complete reference identities, data bytes/order/labels,
training/evaluation settings, learned initialization, parameter counts and
software/runtime. Shared numerical source is checked against archived snapshots.
The older `spatial_linearpolar` name is an exact alias of `spatial_ordinarypolar`;
only its explicitly checked source migration and the unrelated added ordinary
Fourier arm are allowed beyond registration, guards and reporting edits. Other
numerical source changes fail preparation. GPU-model differences are recorded.

This is an exploratory LP input–component comparison. It does not isolate the
two components, or Fourier from radial spacing. Existing bare SqueezeNet results
remain context in the previous study, not a matched enhanced-model comparator.
A later SqueezeNet question would require its own explicit four-fit budget.

## Cluster: pull and enter a CPU allocation

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

**Inside the CPU allocation**, load and activate the same environment used for
previous KTH training, then prepare:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-prepare-$USER"

python -m lpspecnet.matched prepare \
  --study kth_flp_components_224_v1 \
  --data-root "$PWD/data/KTH-TIPS2-b" \
  --config configs/matched_kth_flp_components_224.json
```

Expect **12 frozen controls and FOUR new fits**. This hashes/validates data and
completed controls; it does not train. It refuses an existing study directory,
mismatched references or different software. Diagnose a mismatch rather than
bypassing the check or automatically rerunning controls. After success:

```bash
exit
```

## Cluster login node: submit all four together

The array worker activates `texture_cnn` itself; the submit helper also needs
Python in the login shell.

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
LP_MAX_PARALLEL=4 bash slurm/submit_matched.sh \
  kth_flp_components_224_v1 "$PWD/data/KTH-TIPS2-b"
squeue -r -u "$USER"
```

One array, indices **0=A, 1=B, 2=C, 3=D**, up to four concurrent GPUs. Each fit
requests 1 GPU, 8 CPUs, 32 GB and 8 hours. Log files are
`runs/kth_flp_components_224_v1/slurm/<array-id>_<index>.out` and `.err`;
the job name is `lp_kth_flp_components_224_v1` (squeue may truncate it).
Use `--dry-run` to preview. Submit once; inspect incomplete runs before using
`--resume --indices ...`. Do not pull/edit frozen source while training runs.

## After all four finish: compact pack on a CPU allocation

Use the same CPU-allocation command and environment activation as step 2, then:

```bash
python tools/transfer_matched.py pack --study kth_flp_components_224_v1 \
  --output exports/kth_flp_components_224_v1_compact.tar.gz
du -h exports/kth_flp_components_224_v1_compact.tar.gz
exit
```

Default export includes predictions, histories and provenance, **not
checkpoints**. The older reference studies are not repacked or duplicated.

## Mac: download, import, plot and compare

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/kth_flp_components_224_v1_compact.tar.gz" incoming/
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/kth_flp_components_224_v1_compact.tar.gz
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/kth_flp_components_224_v1 --analysis-id v1
```

Both reference studies are automatically located alongside the new result
folder and checked against the frozen contract. No `--reference-results` flag
is needed. The existing studies and analyses are unchanged. A second analysis
requires a new ID such as `v2`; an existing analysis cannot be overwritten.

## Outputs and stopping rule

New raw artifacts: `runs/kth_flp_components_224_v1/` and
`results/kth_flp_components_224_v1/`. Analysis lives at
`results/kth_flp_components_224_v1/analysis/v1/` and contains:

- Summary, per-run metrics, means/descriptive fold SD, all paired contrasts and
  provenance identifying the 12 reused controls and four new runs.
- Native and worst-rotation accuracy plots, per-fold accuracy and rotation
  accuracy/consistency curves: three PNG/PDF pairs.
- Four convergence PNG/PDF pairs: training-mode and clean evaluation-mode
  training loss/accuracy, with all four input/component cells and each fold.
  Accuracy axes explicitly use percent. Evaluation-mode training is **not a
  validation/test set**.
- `convergence.csv`: final training metrics and existing 25-epoch tail flags.
  Below 99% clean training accuracy or meaningful residual tail-loss improvement
  triggers review, not additional fits. There are no per-epoch held-out curves.

Primary: enhanced FLP minus enhanced spatial ordinary-polar native balanced
accuracy. Secondary: worst of the 13 added rotations per model, then averaged,
rotation curves and consistency. `paired_differences.csv` also reports the
component interaction `(FLP_on − FLP_off) − (SP_on − SP_off)` per fold.
SD/ranges are descriptive, not confidence intervals; training folds overlap.
Report all folds and both favorable/unfavorable outcomes. **Stop at four new
fits**, with no automatic SqueezeNet additions, extra epochs, seeds, datasets,
augmentation trials or inference timing. No prediction of a Fourier gain is
part of this protocol.

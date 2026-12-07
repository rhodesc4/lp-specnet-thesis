# Outex: LP-SpecNet vs SqueezeNet 1.1 at 224×224

Study ID: `outex_squeezenet_224_v1`. Exactly **24 fits**, all new:

| Backbone | Neither | BlurPool only | Circular only | Both |
|---|---:|---:|---:|---:|
| CNN-only LP-SpecNet | 3 seeds | 3 seeds | 3 seeds | 3 seeds |
| Torchvision SqueezeNet 1.1 | 3 seeds | 3 seeds | 3 seeds | 3 seeds |

Seeds 42, 43, 44. Every fit sees the same one-channel **spatial ordinary
(linear-radius) polar** input, at 224×224. This compares backbones and the two
components, not representations. No Fourier, DSP, Cartesian or pretrained arm.
The 128×128 Outex source images are bilinearly resized to 224 before the shared
polar transform; this does not add source detail. Source IDs, split, center,
radial support and per-image min-max normalization are identical across arms.

## Fixed training and interpretation

- Official TC10-r split: 24 classes, 480 training and 3,840 held-out test images.
- 150 epochs, batch 32, Adam 3e-4, weight decay 1e-4, cosine decay to zero.
- No augmentation, class weighting, label smoothing or pretraining. FP32,
  deterministic algorithms, no TF32. Exactly 15 updates per epoch.
- Fixed final checkpoint only. No validation/test checkpoint selection; the
  test set is evaluated once per completed fit, across the registered grid.
- Within each backbone/seed, all four cells start with identical learned
  parameters, verified by a separate parameter hash (BlurPool has extra fixed
  buffers). Batch order is paired across all models with an independent RNG.
- Architecture-specific dropout, normalization and heads are retained. This
  is a common-recipe controlled ablation, not evidence of either model's
  separately tuned optimum. A poorly fitted baseline makes a superiority
  claim inconclusive; do not quietly add tuning or training fits.

SqueezeNet keeps its stock 1.1 Fire modules, channel widths, pooling geometry,
dropout 0.5 and classifier ReLU. Only its input stem becomes one-channel and
its output becomes 24 classes. The new stem uses the Torchvision convolution
initialization; the task head retains the stock head initialization. LP-SpecNet
uses its existing CNN-only architecture and head.

BlurPool uses the existing fixed separable `[1,2,1]` filter before **all four
stride-2 subsamplings, including the stem**, in both backbones. A strided
convolution becomes dense convolution/nonlinearity followed by BlurPool;
SqueezeNet's max-pools become stride-one max-pools followed by BlurPool.
SqueezeNet's final feature shape remains 13×13 for every cell. The earlier
LP-SpecNet experiments left the stem unfiltered; their results are not reused.

Circular padding wraps the **angular/height axis only**, at convolutions that
already need padding and at added BlurPool filters. Radius never wraps.
SqueezeNet's originally unpadded stem and max-pools stay unpadded; its padded
Fire 3×3 convolutions are wrapped. With circular off, convolution padding is
zero and BlurPool padding is reflection, matching the existing components.
Thus circular padding does not guarantee exact rotation invariance of the
whole network: unpadded operations and subsampling still matter.

## Evaluation and convergence

Primary: native held-out balanced accuracy. Compare LP-SpecNet minus SqueezeNet
within each of the four component cells, paired by seed. Secondary: minimum
balanced accuracy over the same additional synthetic rotation/translation grid
(13 angles, 9 translations), plus exact angular array rolls. Translations are
0/±4/±8 pixels after resizing; rolls are 0, 1, 7, 28, 56, 84, 112 angular bins.
Native acquisition rotations, synthetic image rotations and exact array shifts
are distinct. Worst-grid accuracy is calculated per fit, then averaged.

Every epoch records:

1. Training-mode loss/accuracy, with dropout and any batch statistics active.
2. Evaluation-mode loss/accuracy on the entire **training** split, with dropout
   disabled and running batch statistics used.
3. Learning rate and elapsed epoch time.

Analysis saves all 24 histories as curves and a `convergence.csv` with final
training metrics, the minimum evaluation-mode training accuracy in the last
25 epochs and the fitted late loss slope. Review flags are final evaluation-mode
training accuracy below 99%, or a fitted relative loss decrease above 5% over
25 epochs when mean loss exceeds 0.001. These are transparent diagnostics,
not proof of convergence, success gates, or automatic triggers for extra fits.
No new checkpoint-evaluation jobs are necessary.

## Cluster login node: pull and request CPU allocation

Finish previous studies before pulling; each prepared study freezes source.

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=4G --time=00:30:00 --chdir="$PWD" --pty bash
```

## Inside the CPU allocation: activate the environment and prepare

The prompt should now show the allocated compute node. Activate the environment
here even if it was active on the login node.

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__)'
python -m lpspecnet.matched prepare --study outex_squeezenet_224_v1 \
  --data-root "$PWD/data/Outex-TC-00010" \
  --config configs/matched_outex_squeezenet_224.json
exit
```

Preparation verifies and hashes data, registers the 24 jobs and freezes source.
It does not train. Use the dataset's actual root if it is stored elsewhere.
Do not prepare over an existing study or change tracked source until jobs finish.

## Back on the login node: submit all 24

The wrapper only reads the manifest and submits jobs. Each GPU job activates
the environment itself. Keep the existing compatible Torch/Torchvision versions
throughout the study; no downloads or pretrained weights are needed.

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
LP_MAX_PARALLEL=24 bash slurm/submit_matched.sh \
  outex_squeezenet_224_v1 "$PWD/data/Outex-TC-00010"
squeue -r -u "$USER"
```

This submits array **0–23%24**, permitting all 24 tasks simultaneously subject to
cluster resources and account limits. Each retains the existing 1-GPU, 8-CPU,
32-GB, 8-hour allocation. The 24-task limit is not a promise that 24 GPUs will
be available. Add `--dry-run` to preview without submitting. GPU model and
software are recorded per run; mixed GPU models must be disclosed and epoch
times must not be treated as an inference latency benchmark.

Logs: `runs/outex_squeezenet_224_v1/slurm/`. Check statuses with:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m lpspecnet.matched status --study outex_squeezenet_224_v1
```

For a failed or timed-out job, inspect its log, then resume only its unfinished
array indices with the existing `--resume --indices ...` options. Example for
index 7 only (do not resubmit a running or completed task):

```bash
LP_MAX_PARALLEL=24 bash slurm/submit_matched.sh \
  outex_squeezenet_224_v1 "$PWD/data/Outex-TC-00010" --resume --indices 7
```

## After all 24 complete: compact pack on a CPU node

Request a CPU allocation as above, activate `texture_cnn`, then:

```bash
python tools/transfer_matched.py pack --study outex_squeezenet_224_v1 \
  --output exports/outex_squeezenet_224_v1_compact.tar.gz
du -h exports/outex_squeezenet_224_v1_compact.tar.gz
exit
```

The pack command requires all registered fits. No checkpoints or full class
score arrays are transferred by default. Original checkpoints stay on the
cluster for recovery. Packing validates results and compresses them; CPU-node
allocation keeps that work off the login node.

## Mac: copy, import, analyze

Activate the usual local Python environment containing Torch/Torchvision first.

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
scp USERNAME@CLUSTER_HOST:/path/to/projects/lp-specnet-thesis/exports/outex_squeezenet_224_v1_compact.tar.gz incoming/
python tools/transfer_matched.py import \
  --archive incoming/outex_squeezenet_224_v1_compact.tar.gz
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m lpspecnet.matched_analysis \
  --results results/outex_squeezenet_224_v1 --analysis-id v1
```

Everything stays in the same structure:

```text
runs/outex_squeezenet_224_v1/
  protocol.json, manifest.json, jobs.json, source_manifest.json
  slurm/
  <backbone>__bp-<0|1>__circ-<0|1>__seed-<seed>/
    last.pt, history.csv, metadata.json, environment.txt, attempts.jsonl, status.json
results/outex_squeezenet_224_v1/
  provenance/                         # frozen source snapshot and manifests
  <backbone>__bp-<0|1>__circ-<0|1>__seed-<seed>/
    physical.npz, exact_roll.npz, conditions, metrics, history, metadata, completion hashes
  analysis/v1/
    SUMMARY.md, analysis_manifest.json
    per_run_metrics.csv, aggregate_metrics.csv, transformation_metrics.csv
    paired_effects.csv, convergence.csv
    figures/                         # PNG and PDF, six figures each
```

Figures include training-mode convergence, evaluation-mode convergence, native
and worst-grid comparisons, physical rotation, exact rolls, and translation /
rotation heatmaps. Component effects and interactions are paired within seeds;
three-seed SD/ranges are descriptive and not population confidence intervals.
Analyses and imported studies refuse overwrites. Use a new analysis ID to retain
an earlier analysis. Historical diagnostic scripts remain specific to their
original studies and are not needed for this ablation.

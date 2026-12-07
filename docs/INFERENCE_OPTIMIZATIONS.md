# Inference optimization check — Outex, zero new fits

Study: `outex_inference_opt_v1`. This answers whether two implementation changes
reduce batch-one latency while preserving the existing model's predictions.
It does not search for accuracy improvements or change the training recipe.

## What changes, and what stays fixed

The current input is grayscale → center-square crop/resize to 224×224 → spatial
ordinary polar → per-image min/max scaling to [0,1]. Constant images become
zeros. This input normalization stays the same. Inside LP-SpecNet there are ten
BatchNorm2d layers following convolutions. At inference each uses its saved
running mean/variance and learned scale/bias, not the current image's statistics.
SqueezeNet 1.1 has no BatchNorm layers.

At evaluation time BatchNorm is an affine transformation of each convolution
output channel. If the convolution gives `z = W*x + b`, and BatchNorm gives
`a*z + c`, the combined convolution uses `W' = a*W` and `b' = a*b + c`.
Here `a = gamma / sqrt(running_variance + epsilon)` and
`c = beta - a*running_mean`. PyTorch's `fuse_conv_bn_eval` performs the rewrite.
It is mathematically equivalent, but floating-point rounding can differ. This
is an inference-only copy; the original checkpoint and training model are not edited.

Circular convolutions currently pad the angular axis by wrapping its boundaries,
then explicitly allocate radial zero-padding, then convolve with no built-in
padding. The rewrite keeps angular wrapping and lets Conv2d add radial zeros
internally. It removes a separate padding operation; it does not change polar
coordinates, remove circular padding, or change BlurPool. These checkpoints
already have BlurPool disabled. Whether the rewrite is faster depends on the
GPU/backend and is the question being measured.

Two **final seed-42** checkpoints from `outex_training_check_v1` are used:

| Backbone | Execution versions |
|---|---|
| LP-SpecNet | baseline, BN folding only, radial padding only, both |
| SqueezeNet 1.1 | baseline, radial padding only |

Six execution versions, two checkpoints, **zero training fits**. Both backbones
retain circular padding, no BlurPool, the same 224×224 ordinary-polar inputs,
and FP32. No quantization, augmentation, learning-rate changes or compiler tuning.
The baseline is rerun in this job; earlier timings used different checkpoints
and potentially different hardware, so they are not the speedup denominator.

## Checks and measurements

Before timing, the worker rebuilds the models using the original training-source
snapshot and verifies checkpoint identity, hashes, dataset and source results.
It checks all official held-out images at batch 32 on native inputs, the original
117 synthetic rotation/translation conditions, and seven exact angular rolls.
An additional check uses batch 1 on one fixed native image per class. Batch-one
class probes are repeated for each timing round. These checks are not timed.

Optimized outputs are compared with a fresh original-model execution on the same
GPU. The native baseline is also compared with the archived source result.
Frozen tolerances are `rtol=1e-3`, `atol=1e-4`; **every predicted class must agree**.
Per-condition output differences, disagreements and balanced accuracies are
saved. If the source archive has compact class predictions, that archive check
can verify classes only; fresh baseline comparisons still check logits.
A failure is saved and marks that execution version **not eligible** as an
equivalent optimization. The job still saves its measurements for diagnosis.
Do not relax tolerances or discard disagreeing images after seeing results.

All six versions run sequentially on one GPU in an exclusive Slurm allocation.
There are three fixed randomized rounds, with 50 warm-up and 200 timed calls
per stage/version/round. Measurements retain one Torch/OpenCV CPU thread,
deterministic algorithms and TF32 disabled, matching the prior timing protocol.
The same four stages are measured independently:

- preprocessing from an already decoded PIL image;
- synchronous upload of a prepared input;
- network execution with one resident input;
- decoded image through preprocessing/upload/network to CPU logits.

The complete path excludes disk I/O, decoding, model loading, parity validation
and warm-up. Stage medians must not be summed. Operator profiling happens after
timing and includes padding, convolution and normalization operators. Profiler
parent/child totals overlap; do not sum them. CUDA allocator peaks cover the
model plus one input, not host RAM, complete device memory or energy. GPU/node,
software versions, clocks, temperature and power snapshots are recorded.

The job requests 1 GPU, 4 CPUs, 32 GB, an exclusive node and an **8-hour ceiling**
for the full parity grid. This is a limit, not an expected duration. There is no
job array: simultaneous versions would compete for resources and spoil timing.

## Cluster login node: pull, then request a CPU node

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=8G --time=01:00:00 --chdir="$PWD" --pty bash
```

## Inside the CPU node: activate, prepare and submit

Preparation checks the completed source study and records the comparison; it
neither trains nor benchmarks. Source checkpoints must remain on the cluster.

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-prepare-$USER"

python -m lpspecnet.inference_timing prepare --optimize \
  --study outex_inference_opt_v1 --source-study outex_training_check_v1

bash slurm/submit_inference_timing.sh \
  outex_inference_opt_v1 "$PWD/data/Outex-TC-00010"

exit
squeue -r -u "$USER"
```

The GPU Slurm script loads and activates `texture_cnn` inside its own allocation.
Append `--dry-run` to the submission command to inspect it without submitting.
Do not pull/edit source after preparation; its checksum is frozen. Submission,
results and analysis refuse overwrites. For a failed timing job, keep its files
and prepare a new study ID (for example `outex_inference_opt_v2`); timing jobs
are not resumed across devices. Inspect the logs and submission record first:

```bash
cat runs/outex_inference_opt_v1/timing_submission.tsv
ls runs/outex_inference_opt_v1/slurm/
```

## After completion: compact pack on a CPU node

Request the CPU allocation from step 2 and activate the environment as in step 3.

```bash
python tools/transfer_matched.py pack --study outex_inference_opt_v1 \
  --output exports/outex_inference_opt_v1_compact.tar.gz
du -h exports/outex_inference_opt_v1_compact.tar.gz
exit
```

This exports scalar measurements, parity summaries, metadata and source snapshots.
It contains **no checkpoints, full prediction arrays or transformed images**.

## Mac: transfer, import, then analyze

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/outex_inference_opt_v1_compact.tar.gz" incoming/

PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" tools/transfer_matched.py import \
  --archive incoming/outex_inference_opt_v1_compact.tar.gz
"$PYTHON_BIN" -m lpspecnet.matched_analysis \
  --results results/outex_inference_opt_v1 --analysis-id v1
```

The usual folders are used:

```text
runs/outex_inference_opt_v1/                 protocol, status, Slurm logs
results/outex_inference_opt_v1/provenance/   source/reference snapshots and hashes
results/outex_inference_opt_v1/benchmark/    raw timings, parity, profiles, memory
results/outex_inference_opt_v1/analysis/v1/   summary, CSV tables, PNG/PDF latency plot
exports/                                   compact transfer archive
incoming/                                  downloaded archive on Mac
```

`equivalence.csv` contains full-grid checks; `benchmark/parity.json` also includes
the batch-one round checks and archived native checks. `paired_speedups.csv`
reports same-backbone, same-round baseline/variant median ratios (above 1 means
faster), their range and eligibility. `latency_summary.csv` reports median, p95
and round variation. Failed parity is labeled on the latency plot and summary.
This is one seed and one device, not a confidence interval over deployment devices.

## TensorRT and the later Jetson step

TensorRT builds a GPU inference engine that can combine operations and select
optimized kernels. A compatible deployment means identifying the Jetson model,
JetPack/CUDA/TensorRT versions, checking that the network (including angular
wrapping and pooling) converts correctly, and checking both predictions and
full-pipeline latency on that device. A cluster engine is not assumed portable
to the Jetson, and cluster speedups are not Jetson performance claims.

TensorRT may already fold Conv-BN automatically, so eager-PyTorch speedups need
not carry over. FP16 would be a separate numerical comparison. This first phase
installs no TensorRT packages and produces no engine; finish the FP32 comparison
before choosing a compatible export/runtime path with the lab device available.

References: [PyTorch Conv-BN fusion](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.fuse_conv_bn_eval.html),
[NVIDIA TensorRT documentation](https://docs.nvidia.com/tensorrt/).

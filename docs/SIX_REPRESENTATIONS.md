# Six representations with a fixed SqueezeNet

Two separate studies, **42 new fits** total. No historical fits are reused:
`outex_representations_224_v1` = 6 representations × seeds 42/43/44 = 18 fits;
`kth_representations_224_v1` = 6 representations × specimen folds a–d × seed 42 = 24 fits.

| Coordinates | Spatial | Fourier magnitude |
|---|---|---|
| Cartesian | SC — Spatial Cartesian (`spatial_cartesian`) | FC — Fourier magnitude Cartesian (`fourier_cartesian`) |
| Ordinary polar | SP — Spatial ordinary polar (`spatial_ordinarypolar`) | FP — Fourier magnitude ordinary polar (`fourier_ordinarypolar`) |
| Log-polar | SLP — Spatial log-polar (`spatial_logpolar`) | FLP — Fourier magnitude log-polar (`fourier_logpolar`) |

“Ordinary polar” means uniformly spaced radius. The old `spatial_linearpolar`
identifier is retained for historical studies; it produces exactly the same
array as the new `spatial_ordinarypolar` name. Old artifacts are not renamed.

## Representation contract

Every image is converted to grayscale, center-square cropped and bilinearly
resized to 224×224 before any representation transform. The common decoder
returns float32 pixel values on the 0–255 scale. Spatial Cartesian keeps that
square. Fourier uses `log1p(abs(fftshift(fft2(x))))`, with the existing FFT helper's
intensity rule: uint8 inputs or float inputs with max > 1 are divided by 255;
float inputs already at max ≤ 1 are retained. No mean subtraction or Hann window.
Magnitude discards phase; this is not the full complex Fourier transform.

Polar mapping uses OpenCV bilinear interpolation with rows = angle and columns
= radius. Spatial center = ((N−1)/2,(N−1)/2); Fourier center = (N//2,N//2), the
shifted DC location. N = 224; j = 0,…,N−1:

- Log-polar radius: `r[j] = exp(j * log(N/2) / N) - 1` (the existing OpenCV law).
- Ordinary-polar radius: `r[j] = j * r_log[N-1] / (N-1)`.
- For ordinary OpenCV warpPolar, use `maxRadius = r_log[N-1] * N/(N-1)`;
  for log-polar use `maxRadius = N/2`. This matches sampled endpoints, rather
  than giving both flags the same nominal radius.
- Apply per-image min-max normalization **after** the full transform, returning
  one contiguous float32 channel in [0,1]. Constant arrays become zeros.

Log compression of Fourier **values** is separate from log spacing of **radius**.
The ordinary/log grids share radial endpoints within each domain. Cartesian
keeps square corners while polar samples a disk; therefore this is a practical
representation comparison, not a lossless change of coordinates with identical
support. Fourier also changes information content by discarding phase.

## Fixed training and evaluation

Scratch torchvision SqueezeNet **1.1** in every arm, one-channel Kaiming-initialized
stem, 24-class Outex or 11-class KTH head. All other stock Fire blocks, max-pools,
dropout and classifier ReLU are retained. Standard padding, **no circular
padding, no BlurPool**, no DSP, pretraining or augmentation. In particular, no
synthetic training rotations, rolls, translations or flips.

All arms use 224×224 inputs, Adam LR **0.0001**, weight decay 0.0001, cosine decay,
batch 32, **300 epochs**, FP32 and the final checkpoint only. This recipe comes
from prior Outex work; it is not separately tuned for each representation.
Initialization and shuffled batch order are paired within a seed/fold; model
parameter counts are identical across the six representations. Training drops
the last incomplete batch; evaluation uses all held-out images.

Outex uses the official TC10-r split: zero-angle training acquisitions, native
held-out rotated acquisitions. KTH holds out one specimen letter within each
material and trains on the other three; all acquisition scales are retained.
The existing byte-identity/leakage and manifest checks apply.

Primary endpoint: native held-out balanced accuracy and paired differences
within each dataset. Secondary: the same 13 additional synthetic evaluation
rotations, 0–180° every 15°, zero translation. Polar zero-roll is a sanity check
only. Additional image rotation happens before the representation transform.
No per-epoch test metrics, test-based checkpoint selection or tuning.

Four convergence figures show training-mode and clean evaluation-mode training
loss and accuracy, with numeric epoch axes and separate representation panels.
Flags are final eval-train accuracy <99%, or fitted relative loss decline >5%
over the last 25 epochs when mean loss >0.001. They require interpretation,
not automatic extra epochs or extra fits.

Analysis saves all paired contrasts versus SC, Fourier minus spatial within
coordinates, ordinary minus Cartesian and log minus ordinary within each domain.
Raw accuracies across datasets/tasks are not pooled. Compare within-task effects
and rankings; one fixed backbone/recipe cannot establish a universal winner.
Outex seed SD describes training variability on one fixed test set; KTH fold SD
describes different specimens, with overlapping training folds and one seed.
Neither is a population confidence interval. Inspect underfitting before ranking.

## Cluster login node: pull and request CPU preparation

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
export MPLCONFIGDIR="${TMPDIR:-/tmp}/lpspecnet-prepare-$USER"

python -m lpspecnet.matched prepare \
  --study outex_representations_224_v1 \
  --data-root "$PWD/data/Outex-TC-00010" \
  --config configs/matched_outex_representations_224.json

python -m lpspecnet.matched prepare \
  --study kth_representations_224_v1 \
  --data-root "$PWD/data/KTH-TIPS2-b" \
  --config configs/matched_kth_representations_224.json
```

Preparation checks raw data and freezes each protocol, job list and source;
it does not train. Expect 18 jobs and 24 jobs respectively. After both succeed:

```bash
exit
```

## Login node: submit both arrays, all 42 eligible concurrently

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn

LP_MAX_PARALLEL=18 bash slurm/submit_matched.sh \
  outex_representations_224_v1 "$PWD/data/Outex-TC-00010"
LP_MAX_PARALLEL=24 bash slurm/submit_matched.sh \
  kth_representations_224_v1 "$PWD/data/KTH-TIPS2-b"
squeue -r -u "$USER"
```

Both commands submit immediately; the second does not wait for the first study
finishing. Scheduling depends on available GPUs/account limits. Each fit gets
1 GPU, 8 CPUs, 32 GB and 8 hours; workers activate `texture_cnn` themselves.
Each group of six indices follows the table order SC, SP, SLP, FC, FP, FLP.
Outex groups = seeds 42,43,44; KTH groups = folds a,b,c,d.

Do not edit/pull source from preparation until completion. Submit each array
once; submission records are in its `runs/<study>/submissions.tsv`. Add
`--dry-run` to preview, or use `--resume --indices N` only for an inspected,
stopped, unfinished job. Resume restores optimizer/scheduler/RNG state and
requires matching runtime/GPU model. Completed runs refuse overwrite.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m lpspecnet.matched status --study outex_representations_224_v1
python -m lpspecnet.matched status --study kth_representations_224_v1
```

## After completion: pack on a CPU node

Request and activate a CPU allocation as in step 2, then:

```bash
python tools/transfer_matched.py pack --study outex_representations_224_v1 \
  --output exports/outex_representations_224_v1_compact.tar.gz
python tools/transfer_matched.py pack --study kth_representations_224_v1 \
  --output exports/kth_representations_224_v1_compact.tar.gz
du -h exports/outex_representations_224_v1_compact.tar.gz \
  exports/kth_representations_224_v1_compact.tar.gz
exit
```

No checkpoints are included by default. Class scores become compact predicted
classes; histories, provenance and conditions remain. No previous reference
study is needed to import or analyze these all-new studies.

## Mac: download, import and analyze separately

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
PYTHON_BIN="python3"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

for STUDY in outex_representations_224_v1 kth_representations_224_v1; do
  scp "$CLUSTER_LOGIN:$CLUSTER_PROJECT/exports/${STUDY}_compact.tar.gz" incoming/ || break
  "$PYTHON_BIN" tools/transfer_matched.py import \
    --archive "incoming/${STUDY}_compact.tar.gz" || break
  "$PYTHON_BIN" -m lpspecnet.matched_analysis \
    --results "results/$STUDY" --analysis-id v1 || break
done
```

Each study keeps its own `runs/<study>/` checkpoints/logs and `results/<study>/`
artifacts. `analysis/v1/` contains SUMMARY.md, per-run/aggregate/paired metrics,
convergence flags, six native confusion matrices and analysis provenance.
`figures/` contains six PNG/PDF pairs: four convergence figures, native/worst
accuracy comparison, and rotation accuracy/consistency. Use a new analysis ID
for reanalysis; existing analyses are preserved. Outex confusion matrices sum
three predictions per original test image, whereas KTH pools one held-out
prediction per original image across folds.

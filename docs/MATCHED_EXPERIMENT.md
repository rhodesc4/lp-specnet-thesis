# Matched spatial LP versus Fourier LP: cluster workflow

This is a new controlled study. It does not silently replace or reproduce every
historical table. Keep each study name unique, such as `outex_lp_v1`; changing a
scientific setting requires a new study and new registered configuration.

## What this experiment fixes

The primary pair receives the same grayscale crops and resolution, initialization
tensors, minibatch order, CNN, angular circular padding, stage BlurPool, optimizer,
epoch count, and evaluation images. No DSP branch or augmentation is involved.
The final epoch is evaluated, with no checkpoint selection from test accuracy.

Fourier input uses the existing `log1p(abs(FFT))` and log-polar remapping.
Spatial input remaps grayscale directly. Both normalize per image after remapping.
The spatial origin is the geometric pixel center `(N-1)/2`; Fourier's is the DC
index `N//2`. These are the appropriate origins for the respective fields, rather
than a half-pixel rotation error. Both use the same output size, nominal radius,
OpenCV logarithmic radial formula, bilinear interpolation, and normalization rule.
OpenCV's radial law remains `log(1+r)`, as audited; this study does not introduce a
new radial sampler at the same time as changing domains.

Two additional Cartesian conditions provide context. They use nonperiodic
padding. Therefore only the LP pair is the tightly matched representation test;
the four arms are not a pure coordinate-only factorial design.

The default configuration has seeds 42/43/44 and 12 jobs. To run only the six
primary fits, **before preparation** make a new config containing just
`spatial_logpolar` and `fourier_logpolar`; retain every other setting. Do not
prepare 12 jobs, run six, and select only those results for a complete-study plot.

## Cluster setup

The Slurm defaults come from the supplied malware project's working example:
partition `gpu`, one GPU, eight CPUs, 32 GB RAM, eight hours, `miniconda3` module,
and the existing `texture_cnn` conda environment. No account/QOS or node exclusion
is guessed. Configure the cluster's account/constraints through its usual sbatch
settings if needed.

```bash
git clone https://github.com/rhodesc4/lp-specnet-thesis.git
cd lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
python -m pip install -e .
python -m unittest discover -s tests -v
```

The synthetic tests use CPU, small fixtures, and temporary directories. They do
not download data or run the scientific sweep. The GPU job checks CUDA and refuses
to fall back to CPU. Use a supported CUDA-enabled Torch/torchvision installation;
do not copy a Mac virtual environment to the cluster. `pip freeze` is saved for
every actual run. Deterministic algorithms and disabled TF32 are used; unsupported
deterministic operations fail visibly rather than silently changing the protocol.

Download **Outex_TC_00010-r** from the [maintainers' release](https://color.univ-lille.fr/datasets/extended-outex/).
Do not mix it with the earlier grayscale TC10 release. Expected layout:

```text
Outex-TC-00010/
  images/*.bmp
  classes.txt
  train.txt
  test.txt
  defs.txt
```

Split/definition files under `000/` or `001/` are also supported by the existing
loader. Preparation checks 24 classes, 20 train and 160 test images per class,
128×128 grayscale rasters, expected native angles, class/angle counts, duplicate
IDs, conflicting labels, and byte-identical train/test images. It records hashes
for every image. These checks establish consistency with the declared format;
retain the official download provenance because counts alone cannot prove release
identity. Duplicate bytes within a split are recorded, not silently removed.

## Freeze the experiment

```bash
python -m lpspecnet.matched prepare --study outex_lp_v1 \
  --data-root /absolute/path/to/Outex-TC-00010 \
  --config configs/matched_outex.json
```

Preparation writes a protocol, image manifest, indexed job list, source hashes,
and a source snapshot. Existing study names are refused. Every job checks these
inputs and image hashes again before training. Paths in the image manifest are
relative to the data root, so transferring it does not change identity.

Do not use `--smoke` with real benchmark data. That option bypasses the official
size/count requirements for synthetic fixtures and permanently labels the entire
study as nonresearch smoke output.

## Submit one job, then the rest

Preview without contacting Slurm or creating scheduler logs:

```bash
bash slurm/submit_matched.sh outex_lp_v1 /absolute/path/to/Outex-TC-00010 --dry-run
```

Start the first registered condition, index 0:

```bash
bash slurm/submit_matched.sh outex_lp_v1 /absolute/path/to/Outex-TC-00010 --indices 0
```

After it completes successfully, submit the remaining default jobs:

```bash
bash slurm/submit_matched.sh outex_lp_v1 /absolute/path/to/Outex-TC-00010 --indices 1-11
```

For a six-job primary-only config, the remaining indices are `1-5`. Consult the
frozen `jobs.json`, not a remembered number, if you change the registered seeds
or representation list. Alternatively submit all indices at once after validating
the cluster setup. The wrapper limits the array to two simultaneous GPUs by default.

```bash
LP_MAX_PARALLEL=2 LP_CONDA_ENV=texture_cnn \
  bash slurm/submit_matched.sh outex_lp_v1 /absolute/path/to/Outex-TC-00010
```

`LP_EXCLUDE=node1,node2` explicitly excludes known problematic nodes when needed.
No historical malware-project exclusion is copied automatically. Native `SBATCH_*`
resource overrides are inherited. Training hyperparameters come only from the
frozen config, not shell environment overrides.

Monitor:

```bash
squeue -u "$USER"
python -m lpspecnet.matched status --study outex_lp_v1
tail -f runs/outex_lp_v1/slurm/ARRAYID_TASKID.out
```

Completed indices are rejected at submission, not silently overwritten. Submitted
array IDs and indices are recorded in `submissions.tsv`. Jobs run independently;
their scheduling order is not the experiment order.

## Recover an interrupted job

Each completed epoch atomically saves model, optimizer, scheduler, loader RNG,
Torch RNG, history, and protocol identity. Resume an unfinished index explicitly:

```bash
bash slurm/submit_matched.sh outex_lp_v1 /absolute/path/to/Outex-TC-00010 \
  --indices 3 --resume
```

A process lock prevents concurrent writes to the same run. Finished results are
immutable. Failed jobs retain `failure.txt` and status; a scheduler kill may leave
status as `training`/`evaluating`, so also consult `squeue` and the scheduler log.
Resuming replays the last incomplete epoch. Evaluation interrupted after training
is rerun from the final saved state. Runtime compatibility is checked on resume,
including GPU model; request the same device type if the scheduler changes it.
No test metrics influence training or recovery.

## What gets saved

```text
runs/outex_lp_v1/
  protocol.json                 # All scientific choices, code/data identities
  manifest.json                 # Every train/test ID, label, angle, file hash
  jobs.json                     # Array index ↔ representation/seed
  source_manifest.json
  submissions.tsv
  slurm/ARRAYID_TASKID.out/.err
  spatial_logpolar__seed-0000000042/
    metadata.json               # Initialization hash, model size, runtime
    environment.txt             # pip freeze
    attempts.jsonl              # Launch/resume history
    history.csv                 # Training loss, accuracy, LR, epoch time
    last.pt                     # Resumable final/latest state
    status.json
    failure.txt                 # Only when a failure occurred

results/outex_lp_v1/
  provenance/
    protocol.json
    manifest.json
    jobs.json
    source_manifest.json
    source_snapshot.zip
  spatial_logpolar__seed-0000000042/
    metadata.json               # Includes final/checkpoint hashes
    history.csv
    environment.txt
    attempts.jsonl
    physical.npz                # All per-image logits, IDs, labels, native angles
    physical_conditions.json
    exact_roll.npz              # LP arms only; same held-out images
    exact_roll_conditions.json
    metrics.json
    complete.json               # Hashes of every required result artifact
  ...other registered runs...
  analysis/v1/
    SUMMARY.md
    per_run_metrics.csv
    aggregate_metrics.csv
    transformation_metrics.csv
    paired_seed_differences.csv
    paired_comparison.json
    confusion_*.csv
    class_names.json
    analysis_manifest.json
    figures/*.png and *.pdf
```

The result directory contains everything required to regenerate analysis without
reloading the dataset or running a checkpoint. Checkpoints and scheduler logs live
in `runs/`; the default transfer includes both trees **except checkpoint files**
(`.pt`, `.pth`, `.ckpt`). Keep checkpoints on the cluster. The default study saves
117 physical conditions per run and seven exact angular shifts for each LP run.
Allow storage for per-image logits and resumable optimizer states; archive size
depends on prediction compressibility. Training representations are cached in RAM
because this experiment has no augmentation; they are not duplicated on disk.
Cluster originals retain full class scores. The default transfer converts these
scores into compact per-image predicted classes, preserving IDs, labels, conditions,
and input-discrepancy diagnostics. All current accuracy, consistency, confusion,
and paired-bootstrap results are identical. Full scores are needed for future
confidence/calibration analyses; those remain available on the cluster.

## Package, SCP, and import

On the cluster after all registered runs complete:

```bash
python tools/transfer_matched.py pack --study outex_lp_v1 \
  --output exports/outex_lp_v1_compact.tar.gz
```

This validates the complete study before packaging. It includes compact predictions,
metrics, provenance, histories, and scheduler logs. Checkpoints stay on the cluster;
local plotting does not need them. A transfer manifest records their deliberate
omission, so import still verifies the required analysis artifacts. Converted
prediction files receive new checksums; their completion records retain hashes
of the original prediction files and completion record. Source files on the
cluster are never modified. The packer prints the archive size when finished.
Add `--keep-logits` to preserve full class scores in the archive, or
`--include-checkpoints` to include and verify model/optimizer checkpoints.
Use both flags for a full backup. Older full archives remain supported.
An existing archive is not overwritten. Use a new filename if you previously
created a full archive.

Wait for all study jobs to finish before pulling this packaging update on the
cluster: training/resume checks the frozen source, including tools and docs.
If a run needs recovery, retain/restore its original source revision first.
The new pack/import tools can process completed studies made with the old code.
Do not package while jobs are still writing. From your Mac, in the local project:

```bash
mkdir -p incoming
scp YOUR_CLUSTER_LOGIN:/absolute/project/path/exports/outex_lp_v1_compact.tar.gz incoming/
python tools/transfer_matched.py import --archive incoming/outex_lp_v1_compact.tar.gz
```

Replace the login/path with your actual cluster destination. Import verifies
artifact hashes, source order, labels, transformation grids, initialization and
software compatibility; rejects path traversal/symlinks; and refuses an existing
local study directory. If you already have a local study with that name, import
into a separate empty `--root` instead of merging or overwriting it. The default
SCP example assumes the incoming archive name is not already occupied.

## Analyze locally

```bash
python -m lpspecnet.matched_analysis \
  --results results/outex_lp_v1 --analysis-id v1
```

The plotter requires **all** registered jobs. It never picks the best seed or a
convenient subset. A changed/corrupt prediction file or mismatched source/label
order stops analysis. Reanalysis with revised presentation uses a new ID (`v2`),
leaving `v1` intact. Copied-back results can be plotted with CPU only; no dataset
is required.

Seven figure families are generated in PNG and PDF: training curves, native and
worst-grid accuracy, physical rotation accuracy/consistency, translation–rotation
heatmaps, exact-roll accuracy/consistency, paired Fourier-minus-spatial differences,
and native confusion matrices. Raw tables accompany every comparison. Plots show
all seed points or a seed range rather than disguising seed spread as uncertainty
about independent datasets.

## Scientific interpretation

- **Native** means the original official test image, which already has a held-out
  acquisition angle. Added rotation angles are relative to that image.
- Physical perturbations compose translation then rotation into one bilinear
  warp around `(N-1)/2`, using reflected borders. This avoids a second interpolation
  pass but still changes boundary content. The zero condition is checked against
  the untouched image.
- Exact rolls shift the representation, not the physical image. Seven fixed
  diagnostic shifts are saved; this is not a dense 101-angle invariance proof.
- The primary robust metric is minimum class-balanced accuracy across the frozen
  physical grid, averaged over seeds. The per-image fraction always classified
  correctly is saved separately. They are different risk measures.
- Bootstrap intervals resample texture classes, keeping images/angles together
  and averaging the paired fitted seeds. They are conditional on these models
  and this suite; they do not quantify new-specimen generalization. Three seeds
  are an instability screen, not conclusive evidence by themselves.
- Saved `input_relative_l2` is raw representation change, **not** shift-aligned
  equivariance error. Do not compare it across domains as a causal proof.
- The default retains the unfiltered stem and audited radial sampler so the
  representation comparison does not simultaneously introduce a new architecture.
- No automated plot declares publication success. A positive result still needs
  the support/weighting control and independent instance-held-out confirmation
  proposed in the audit. Inspect convergence before interpreting weak controls.

## Historical scripts

Existing `experiments/train_*.py`, `reproduce/*.sh`, `tools/summarize_results.py`,
and paper `figures/` scripts remain historical entry points. They keep their prior
output conventions. Do not feed their JSON into this study's analyzer, and do not
mix their `plots/` outputs into a new study. See `docs/LEGACY_EXPERIMENTS.md`.

# Bounded spatial linear-polar versus log-polar control

Status: implementation ready; no new benchmark results yet. This is the explicitly
chosen follow-up in audit §10.2, added after the Fourier comparison and inference
diagnosis. It is a new bounded question, not a repeat of the Fourier sweep.

## Question and fixed budget

Does the existing logarithmic radial allocation improve rotation/translation
robustness over ordinary, equally spaced polar radii?

`outex_polar_v1` trains **three new spatial linear-polar models**, seeds 42/43/44,
150 epochs. It reuses the three completed spatial log-polar models from
`outex_lp_150_v1` through a frozen reference contract. No Fourier models, new
Cartesian models, architecture variants, scale experiments or additional seeds
are included. Existing results/checkpoints are never overwritten or merged.

The two arms share the source images and official split, 200×200 output, angular
sampling, pixel-center origin, per-image normalization, CNN, circular angular
padding, stage BlurPool, initialization, minibatch order, optimizer, cosine
schedule, batch size and fixed-final-epoch selection. There is no augmentation.
Training and evaluation use the existing common runner and GPU Slurm script.

OpenCV's existing log-polar samples follow
`r[j] = exp(j * log(N//2) / N) - 1`, for `j=0,...,N-1`.
The linear control uses `r[j] = j * r[N-1] / (N-1)`.
At N=200 both sample radii 0 through 96.723722 pixels; the nominal OpenCV
linear maxRadius is adjusted to 97.209771 pixels. Giving both transforms
maxRadius=100 would produce different last sampled radii and confound support.
A coordinate-ramp check verifies the installed OpenCV sampling law before
preparation. All registered radii are saved in the protocol.

Changing radial allocation necessarily changes information weighting and local
sampling density. This is not a comparison with identical sampled information.
Both mappings turn ideal centered rotation into an angular shift. This experiment
therefore tests the utility of radial spacing, not whether only log-polar can
handle rotations. It does not test scale robustness or a true log(r) sampler.

## Frozen comparison and decision rule

Preparation verifies the complete reference study, dataset identity, compatible
scientific source, and software versions. It records the reference protocol,
metadata, histories and semantic prediction checksums. Analysis verifies those
identities again, plus paired seeds, initialization, parameter counts and training
software/device settings. Compact predictions have the same identity as their
original class-score predictions. No reference checkpoint is needed locally.

The primary endpoint remains mean-over-seeds **worst-grid balanced accuracy**
across the existing 117 rotation/translation conditions. Positive differences in
all new tables mean **log-polar minus linear-polar**. The exploratory practical
target is at least +2 percentage points with no more than 1 point native accuracy
harm. Also inspect individual seeds, convergence, rotation-only curves, exact-roll
curves, and per-image all-condition correctness. The worst-grid endpoint includes
translations and must not be described as a pure rotation score.

If the practical benefit is absent, stop claiming log-radius is necessary on this
task. A near tie or an interval crossing zero does not establish equivalence.
If there is a credible benefit, define a mechanism and independent confirmation
before spending more compute. Outex has already been inspected repeatedly;
this is exploratory, and class-bootstrap intervals remain conditional on the
fitted models and this suite. Do not choose follow-ups to rescue a favored arm.

## Pull and prepare once on a CPU node

On Athena, after previous jobs have finished:

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=4G --time=00:30:00 --chdir="$PWD" --pty bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m lpspecnet.polar_control prepare --study outex_polar_v1 \
  --reference-study outex_lp_150_v1 \
  --data-root "$PWD/data/Outex-TC-00010" \
  --config configs/matched_outex_linearpolar_150.json
exit
```

This validates the old results and image hashes and freezes the new study; it
performs no training. Use this specialized preparation command, not the original
`lpspecnet.matched prepare`, because the comparison must register its reference.
The completed reference must remain in `results/outex_lp_150_v1` on the cluster.
If preparation reports software drift, restore the original `texture_cnn`
environment; do not edit saved metadata to bypass the check. Do not update code
or packages between preparation and completion. Existing study names are refused.

## Submit all three at once

Back on the login node:

```bash
cd /path/to/projects/lp-specnet-thesis
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
LP_MAX_PARALLEL=3 bash slurm/submit_matched.sh \
  outex_polar_v1 "$PWD/data/Outex-TC-00010"
squeue -r -u "$USER"
```

The array is indices 0–2; the wrapper reads the frozen jobs manifest. Each job
uses the same resources as the previous study. Histories, final checkpoints and
scheduler logs go to `runs/outex_polar_v1`; per-image evaluations and provenance
go to `results/outex_polar_v1`. Use the existing explicit `--resume --indices ...`
workflow for failed/interrupted jobs only, after inspecting their logs.

## Pack after all three complete

On the cluster, in the same environment/project:

```bash
python tools/transfer_matched.py pack --study outex_polar_v1 \
  --output exports/outex_polar_v1_compact.tar.gz
```

Only the new study is packed. Checkpoints and full score vectors stay on the
cluster; the existing reference is not duplicated. Pack output reports size.
For a CPU allocation rather than the login node, reuse step 2's allocation and
environment commands, run the pack command there, then exit.

## Copy and analyze on Mac

In your local project environment:

```bash
cd "/path/to/lp-specnet-thesis"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p incoming
CLUSTER_LOGIN="USERNAME@CLUSTER_HOST"
CLUSTER_PROJECT="/path/to/projects/lp-specnet-thesis"
scp "${CLUSTER_LOGIN}:${CLUSTER_PROJECT}/exports/outex_polar_v1_compact.tar.gz" incoming/
python tools/transfer_matched.py import \
  --archive incoming/outex_polar_v1_compact.tar.gz
python -m lpspecnet.matched_analysis \
  --results results/outex_polar_v1 \
  --reference-results results/outex_lp_150_v1 \
  --analysis-id v1
```

Keep the already imported reference study in place. Analysis creates
`results/outex_polar_v1/analysis/v1/`: summary, per-run/aggregate/transformation
CSVs, paired differences/intervals, confusion matrices, analysis provenance, and
eight figure families in PNG/PDF, including both training- and evaluation-mode
learning curves. Positive paired differences favor log-polar. The analyzer loads
only the registered spatial LP reference runs into the comparison, after verifying
the entire old study. It does not modify either study's scientific artifacts.

## Research positioning and the next decision

Rotation-robust texture classification is established prior work:
[Marcos, Volpi and Tuia (ICPR 2016)](https://arxiv.org/abs/1604.06720) tested
rotation-tied filters on textures with different train/test orientations.
[CyCNN (2020)](https://arxiv.org/abs/2007.10588) directly combines input polar
mapping with cylindrical convolution, evaluated on rotated MNIST, CIFAR-10 and
SVHN. [Polar Transformer Networks](https://arxiv.org/abs/1709.01889) also precede
this project. These are related ideas, not measurements of this exact pipeline;
they rule out treating polar rotation handling itself as the new contribution.

A candidate research question is: **when does coordinate-induced invariance
survive finite sampling while preserving the information needed for recognition?**
The saved results motivate it: optimization budget changed the apparent domain
ranking, and exact representation rolls did not reproduce physical-image
behavior. They do not yet establish a new general principle.

A potentially stronger contribution would connect a predictive account of
sampling/support error to recognition, then show a principled remedy or useful
regime across independent data. A new sampler, learned center, window or blur is
not automatically novel; those need a targeted prior-work comparison. Compare
against spatial polar methods, rotation-equivariant models and appropriately
trained Cartesian baselines under a capped fair protocol. Any practical-efficiency
claim must count preprocessing and full inference cost.

This control is a decision point, not the start of that entire program. A positive
result would motivate explaining why radial allocation matters. A negative result
would favor the simpler polar account and remove log-specific rotation claims.
A scale/instance-held-out study remains a separate possible route from the audit,
not an automatic response to an unfavorable rotation result. Current evidence is
useful research but does not yet establish a strong CVPR contribution or acceptance
prospect. No training beyond these three fits is prescribed here.

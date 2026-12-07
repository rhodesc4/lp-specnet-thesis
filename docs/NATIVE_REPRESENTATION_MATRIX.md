# UIUC and DTD Representation Study Plan

Finalized experiment design • 28 October 2026 • Implementation authorized; original UIUC source and DTD release verified

2 November update: all 486 native-color baseline cells are complete (450 new
fits plus 36 reused Outex controls). The UIUC/KTH RGB/DTD SP/FLP both-ON
follow-ups are also complete: 60/24/60 new fits, respectively. No baseline fits
remain to submit. The commands below are retained as the reproduction record;
do not rerun completed studies. Refresh the shared OFF-only overview with
`python tools/plot_representation_backbones.py --native-matrix --analysis-id v2`.
The later [EuroSAT](EUROSAT_RGB_64.md) and [CIFAR-10](CIFAR10_RGB_32.md) studies have separate guides.

Study six image representations with LP-SpecNet, SqueezeNet 1.1 and ResNet-18.
The primary question is how changing the representation affects each backbone
within each dataset, and whether those effects differ across datasets and
backbones. Preserve source color: RGB for color datasets, one channel for genuinely
grayscale datasets. Retain completed bare-backbone results only when their
color and training contracts match. Repeat training only to answer a declared new question or
correct an identified mismatch, not to put outputs into one folder.

Implementation and workflow setup are now authorized; no cluster benchmark jobs
have been submitted by the assistant. The completed eight-fit KTH component
ablation remains separate. See the execution guide for validated commands.

## Experiment matrix

The model/representation/repetition budget and color rules are finalized. Use
the verified author-hosted UIUC originals and the verified official DTD release.
The user has authorized implementation and requested submission commands;
cluster benchmark submission remains user-operated.

Every numeric cell below denotes all ten specified splits for that dataset, one
training initialization per split. All three models receive the same image
partitions and six deterministic representation tensors.

| Input | ID | UIUC LP | UIUC SqueezeNet | UIUC ResNet-18 | DTD LP | DTD SqueezeNet | DTD ResNet-18 |
|---|---|---:|---:|---:|---:|---:|---:|
| Spatial Cartesian | SC | 10 | 10 | 10 | 10 | 10 | 10 |
| Spatial ordinary polar | SP | 10 | 10 | 10 | 10 | 10 | 10 |
| Spatial log-polar | SLP | 10 | 10 | 10 | 10 | 10 | 10 |
| Fourier magnitude Cartesian | FC | 10 | 10 | 10 | 10 | 10 | 10 |
| Fourier magnitude ordinary polar | FP | 10 | 10 | 10 | 10 | 10 | 10 |
| Fourier magnitude log-polar | FLP | 10 | 10 | 10 | 10 | 10 | 10 |
| **Total fits** | | **60** | **60** | **60** | **60** | **60** | **60** |

**UIUC: 180 new fits. DTD: 180 new fits. Total: 360 new fits.** This is a
declared full reporting budget, not a launch request. There is no additional
three-seed multiplier: seed 42 is paired across the six inputs for each model
and split. Ten partitions do not measure ten independent initialization seeds.
A smaller execution batch may check the workflow, but the reported study must
complete the declared matrix regardless of which model or input performs best.

## Dataset partitions

| Dataset | Proposed partitions | Fit / validation / test per partition | Model and loader seed | Aggregation unit |
|---|---|---|---|---|
| UIUC | Ten reproducible stratified image splits, split seeds 0–9 | 15 / 5 / 20 images per class; totals 375 / 125 / 500 for the verified 25-class original release | 42 in every split | Image split |
| DTD | Official split IDs 1–10, all three files retained | 40 / 40 / 40 per class; official totals 1,880 / 1,880 / 1,880; screened test scoring uses 1,867–1,874 images | 42 in every split | Official split |

For UIUC, sort classes and relative image paths before assigning partitions.
Draw 20 images per class for the training pool with split seed s, and reserve
five of those for validation with seed 1000+s; the other 20 are test images.
Save the resulting paths and hashes so the definition does not depend on future
file ordering. This retains the historical UIUC partition sizes while replacing
its validation-selected checkpoint with the fixed final-epoch primary policy.
If the local collection is not exactly the expected complete dataset, resolve
its provenance before assigning splits; do not silently drop or pad classes.

For DTD, use the primary category classification task and the official
trainN.txt, valN.txt and testN.txt files. Do not merge validation into training
for this primary study. The old paper's train-plus-validation fits therefore
are not controls for this matrix. The official source describes ten partitions
with 40 images per class in each part: [DTD documentation](https://www.robots.ox.ac.uk/~vgg/data/dtd/).

Validation is held aside for diagnostic curves, with no training, checkpoint
selection, early stopping or hyperparameter changes based on it in this fixed-
recipe primary matrix. Record validation metrics consistently for all new arms;
the primary score always uses epoch 300. This preserves the primary selection
rule used on Outex/KTH even though those studies lack these validation curves.

UIUC source provenance is resolved: use the original release linked from
[Svetlana Lazebnik's university page](https://slazebni.cs.illinois.edu/), downloaded
from [the author's archive](https://slazebni.cs.illinois.edu/research/uiuc_texture_dataset.zip).
All 1,000 JPEGs fully decode, are 640×480, and contain one grayscale channel;
there are exactly 40 files in each of T01–T25 and no exact byte/pixel duplicates.
The archive SHA-256 is `5ca083323c83ef5987add3054869776be1beb689111e7b800caae8bc1eb8722b`.
The source root is `/path/to/training_data/UIUC_original`.
Use its original `Txx/Txx_nn.jpg` paths for future split assignment; do not merge
in the old 331×331 UIUCTex_merged files. Source JPEG bytes remain unchanged.
The dataset has no RGB information to preserve. Near-duplicates and common-source
photographs are not exhaustively checked. Group related sources if identified
before freezing partitions. Neither UIUC image splits nor DTD splits prove
unseen-specimen generalization. See the [source verification rules](NATIVE_REPRESENTATION_STUDY.md).

The local DTD archive's MD5 matches torchvision's checksum for Oxford's official
release (`fff73e5086ae6bdbea199a49dfb8a4c1`); no redownload is needed.
DTD's official filename partitions are disjoint, but 17 exact duplicate pairs
cross partition boundaries. Preserve the official train/validation files and
all predictions. Primary DTD scoring excludes test images whose decoded-pixel
identity occurs in either training or validation, then retains only the
lexicographically first path for each remaining test identity. Report macro
balanced accuracy over all 47 classes using the retained per-class denominators.
The exact retained counts for split IDs 1–10 are 1870, 1872, 1874, 1874, 1873,
1870, 1871, 1872, 1870, 1867. This is explicitly a modified evaluation, not an
unqualified official DTD benchmark score. Also report the complete official
1,880-image test score as a secondary result from the same predictions; no
additional fits. Apply the same scoring masks to every model, representation
and synthetic rotation. Training duplicates remain unchanged to preserve the
official training protocol. Validation curves use the full official validation
set and are labeled as diagnostic with known duplicate overlap; no selection
is allowed. Excluding validation identities from the primary test score is a
conservative separation rule, not a claim that unused validation labels trained
the model. Exact-duplicate screening does not guarantee absence of near-duplicates.

Repeated UIUC and DTD partitions overlap. An image may be validation in one
partition and test in another. Do not pool validation results across partitions
to choose a recipe subsequently reported on all their test sets. Any later
selection study requires a separate design, such as nested selection restricted
to each outer training partition. Historical UIUC/DTD results have already been
seen; these datasets are not untouched independent confirmation.

## Dataset color policy

Use native source color rather than converting every dataset to grayscale.
Color is fixed within a dataset across all six representations and all three
models; it is not an additional two-way sweep.

| Dataset | Primary input | Full-inventory evidence and reuse consequence |
|---|---|---|
| Outex TC10-r | One grayscale channel | All 4,320 images are grayscale; existing matched runs remain eligible |
| UIUC author-hosted originals | One grayscale channel | All 1,000 original 640×480 JPEGs have mode L and no RGB content; replaces the old 331×331 copy |
| DTD | Three RGB channels | 5,409 color and 231 grayscale images among 5,640; keep three channels consistently |
| KTH-TIPS2-b | Three RGB channels | All 4,752 images contain color; redo all primary KTH arms in RGB; old grayscale fits are supporting evidence |

The [official KTH download page](https://www.csc.kth.se/cvap/databases/kth-tips/download.html)
describes KTH-TIPS2-b as color PNG images. Full decoding confirms that color is
present in every local KTH image. Naturally grayscale images inside DTD retain
three equal channels; never fabricate color for an entirely grayscale dataset.
Use actual channel values, not the file's RGB mode, to establish color content.
The [source verification rules](NATIVE_REPRESENTATION_STUDY.md)
supersedes the earlier six-sample color check. The local KTH and Outex image
hashes also match the frozen manifests behind the previous grayscale runs.
One KTH decoded-identical pair lies within wool/sample_d; it never crosses the
specimen-held-out train/test boundary. Retain it consistently with the release
and existing folds, and disclose it.

## Common representation and training contract

The main matrix uses the existing bare-backbone recipe. Component-enabled
results are a separate ablation and are never substituted into bare-model cells.

| Item | Fixed rule for every primary arm |
|---|---|
| Input | 224×224; three channels for color datasets, one for grayscale datasets |
| Geometry | Decode, center-square crop, bilinear resize, then representation transform |
| Color | Preserve source RGB where present, using the dataset policy above for every model/input |
| Representation normalization | One per-image min/max over all channels after the full transform; constant tensors become zero; retains the existing rule for one-channel inputs |
| Weights | Scratch initialization; no pretrained weights |
| Components | Circular padding OFF, BlurPool OFF including stem, no DSP/fusion |
| Augmentation | None: no random crops, flips, rotations, translations or angular rolls |
| Training budget | 300 epochs, batch 32, drop incomplete final training batch |
| Optimizer | Adam, LR 0.0001, weight decay 0.0001; existing default betas and epsilon; no gradient clipping |
| Schedule | CosineAnnealingLR, T_max 300, eta_min 0; step once after each training epoch |
| Numerics | FP32, same numerical library/runtime versions and deterministic settings within the comparison |
| Loss | Unweighted cross-entropy; no label smoothing or class reweighting |
| Selection | Fixed epoch-300 checkpoint; no early stopping or test selection |
| Evaluation | eval mode, predictions on all held-out images; DTD primary scoring mask above; no test-time augmentation or ensembling |
| Pairing | Same partitions and independent loader seed across models/inputs; identical learned initial tensors across representations within a model |

The three architectures retain native topology, normalization and dropout.
LP-SpecNet means its CNN backbone only, not the DSP branch. SqueezeNet means
1.1 with native Fire blocks/classifier and a stem matching the dataset channel
count. Preserve the matched constructor/initialization exactly for reused
one-channel runs; freeze and verify a three-channel constructor for RGB arms.
LP-SpecNet likewise uses one or three stem channels. ResNet-18 means the standard
torchvision residual network, with its 7×7, stride-2 stem and max-pool retained,
a dataset-specific class head, no BlurPool or circular wrapping. Use weights=None;
retain the native three-channel stem for RGB and initialize a replacement
one-channel stem with the standard ResNet Kaiming-normal fan-out rule for grayscale.
Record the constructor, channel count, parameters and initialization digest.
Do not reuse the old ResNet trainer as an unverified replacement for the matched
runner. Training tensors, loss, schedule and evaluation must share the matched path.

Identical seeds do not make unlike architectures share identical weights.
Equal epochs and batches mean equal update counts within a dataset/partition,
not equal wall-clock time, FLOPs or parameter count. ResNet-18 is a broader
architecture reference, not a parameter-matched competitor. Different dataset
sizes entail different update counts; report them rather than forcing dataset
protocols to have equal image counts.

For one-channel inputs retain the audited transform definitions from
[the six-representation guide](SIX_REPRESENTATIONS.md).
Fourier inputs are log1p(abs(fftshift(fft2(x)))) with the existing intensity-scaling
rule, no Hann window and no mean subtraction; phase is discarded. Spatial and
Fourier centers retain their respective pixel-center/DC conventions. Ordinary
and log radial sampling share their sampled endpoints within each domain.
Polar tensors put angle on rows and radius on columns. Cartesian inputs retain
square corners whereas polar inputs sample a disk. These are practical input
representations, not lossless coordinate changes with identical support.

For RGB, apply the spatial or Fourier transform independently to R, G and B,
using identical geometry, then stack three channels. Fourier FFTs operate over
the two spatial axes only, not across the channel axis; outputs are three
magnitude channels, not complex real/imaginary pairs. Use the shared whole-image
intensity decision before Fourier transforms (divide all channels by 255 when
the decoded image maximum exceeds 1); apply log1p magnitude, any remapping, then
one global per-image min/max over the complete three-channel tensor. Do not
independently stretch each channel to [0,1], which changes relative channel
amplitudes. This defines the RGB extension checked by synthetic channel/geometry tests;
full-duration CUDA benchmark behavior remains to be observed.
No ImageNet channel mean/std is added to selected models.

Original files are kept at native resolution. The shared input builder performs
center-square cropping and resizing in memory or a separately versioned cache.
For original UIUC, this means 640×480 → central 480×480 → 224×224 before the
representation transform; 80 columns on each side are outside the square crop.
Thus using full-resolution originals does not mean presenting every original
pixel to the model. This is a declared shared geometry policy, not a SqueezeNet
requirement. Keeping the complete rectangular field instead would require a
newly specified common geometry rule for every arm before implementation.
SqueezeNet's RGB stem already takes three channels; its grayscale stem must take
one, consistent with the other backbones and reused Outex path. Classifier heads
match each dataset's class count (25 UIUC, 47 DTD). The new native-color runner implements these stems without changing the legacy
matched numerical path.

All models see the same channel count and representation tensor within a
comparison. Parameter counts can change with input channel count and class head;
report actual counts by dataset. Label color mode in every table, run and manifest.
Do not compare scratch/no-augmentation results with published pretrained scores
as though the training opportunities were matched. Native-color comparisons
across datasets also differ in color availability; they cannot alone attribute
ranking changes to texture versus object semantics.

## Fairness and convergence

This is a controlled fixed-recipe experiment. The justified claim is equal data,
preprocessing, update opportunity and evaluation within each dataset. It is
not a comparison of separately optimized models, and identical learning rates
alone cannot prove equal optimization quality.

For every run, retain training-mode and clean eval-mode training loss/accuracy
for every epoch. For UIUC/DTD also retain validation loss and balanced accuracy
at the same declared frequency, every epoch, without using it for the
primary selection. Test evaluation occurs only after the primary checkpoint is
fixed. Training curves and validation curves must have distinct labels.

Report the existing last-25-epoch convergence diagnostics: final clean training
accuracy below 99%, and a fitted relative tail-loss decline above 5% while mean
tail loss exceeds 0.001. These are review flags, not automatic invalidation or
proof of undertraining; fitting difficulty can be part of the representation
result. Retain failed or weak arms in the study accounting, and distinguish
runtime failures from finite but poorly fitting models. No extra epochs or
learning-rate changes for a favored arm.

If convergence leaves a scientifically important ranking unresolved, report it
as unresolved under the fixed budget. A validation-selected or budget-sensitivity
follow-up must be registered as a separate comparison with equal opportunity
for all affected arms. Do not mix tuned new results with fixed-recipe historical
ones. Broad claims of superiority would require more than this primary matrix.

## Reuse Outex and KTH

The completed six-representation studies comprise 84 verified grayscale fits.
They share 224×224, 300-epoch, Adam/cosine, batch-32, no-augmentation,
final-checkpoint and both-OFF settings. Native-color policy changes their reuse
status: the 36 Outex fits remain eligible; the 48 KTH fits remain useful
**grayscale comparison evidence**, but cannot populate primary RGB KTH cells.
A three-channel network must be trained for every model and representation on KTH.

| Dataset | LP-SpecNet | SqueezeNet 1.1 | ResNet-18 | Complete three-model total |
|---|---:|---:|---:|---:|
| Outex grayscale | Reuse 18 | Reuse 18 | Proposed 18 new | 54 |
| KTH RGB | Proposed 24 new | Proposed 24 new | Proposed 24 new | 72 |
| UIUC original grayscale | Proposed 60 new | Proposed 60 new | Proposed 60 new | 180 |
| DTD RGB | Proposed 60 new | Proposed 60 new | Proposed 60 new | 180 |
| **Total** | **162** | **162** | **162** | **486** |

Completing this native-color four-dataset matrix would require **450 new fits
plus 36 reused Outex fits**. UIUC/DTD remain the core planning scope (360 new).
The proposed Outex/KTH completion now adds 90 fits (18 Outex ResNet + 72 KTH RGB),
not the earlier grayscale plan's 42. Four dataset configurations and the shared runner implement this budget;
preparation on the cluster freezes the actual jobs and source identities.
The 48 old grayscale KTH fits and all component experiments remain separate,
clearly labeled supporting evidence and are excluded from these primary totals.
The completed eight-fit KTH component ablation remains grayscale to match its controls;
its results are retained unchanged. It cannot establish RGB component effects.

Use exactly the old Outex seeds 42/43/44 on its fixed official split and KTH
folds A–D with seed 42 for every new model/input arm on those datasets. Outex training uses
the official zero-angle acquisitions; native tests include acquired rotations.
KTH holds out one specimen letter per class, training on the other three with
all scales retained. Each of the three models must have the same repetition
scheme within a dataset. Repetition schemes need not match across datasets.
Do not pool seed variability and split/fold variability into one uncertainty bar.

Reuse requires verification of data/split identity, exact preprocessing output,
model construction/initialization, training/evaluation semantics, source and
software compatibility, complete predictions/histories, and no hidden selection.
A different source hash caused by adding a dataset or model adapter is not on
its own a reason to retrain; require a narrow compatibility check and tensor/
behavior parity for legacy paths. Never simply disable provenance validation.
Original physical GPU models can differ and must be reported; this matrix makes
no hardware-controlled latency claim.

The KTH RGB rerun above is warranted by the changed color question. Further
reruns are warranted for different preprocessing/support, augmentation, tuned
recipes, different components,
validation-selected checkpoints, changed image partitions, or incompatible
numerical behavior. Rerun all affected comparison arms under a new version.
Merely wanting one dashboard or folder is not a scientific reason to rerun.
Repeating the same protocol also does not undo earlier test-informed choices.

## Outcomes and planned figures

Primary: native held-out balanced accuracy (duplicate-screened for DTD as
defined above), reported for every dataset, model,
representation and split/seed. Also retain ordinary top-1 accuracy, per-class
accuracy, confusion counts and per-image predictions. Aggregate splits equally;
report the aggregation unit, number of partitions and number of training seeds.

Predeclare paired representation contrasts: each input versus SC; Fourier minus
spatial within the same coordinate family; ordinary polar minus Cartesian
within each domain; and log-polar minus ordinary polar within each domain.
Report model-dependent differences in these representation effects. These
contrasts include changes in support, resampling or information content and do
not uniquely identify the physical cause of any gain.

Secondary: the existing 13 additional synthetic image rotations from 0° through
180° in 15° steps, applied before representation construction with the same
interpolation and border rules for every arm. No translations. Report native,
mean-angle and worst-angle balanced accuracy, plus prediction consistency.
Worst means the minimum angle accuracy within each run, then averaged across
runs; it is not the minimum of the averaged curve or a per-image adversarial
score. Keep synthetic rotation separate from Outex acquired rotation. Polar
zero-roll evaluation is only a sanity check, not evidence of roll invariance.

Planned figures: accuracy tables/heatmaps with one panel per dataset; paired
changes relative to SC; representation effects by backbone; rotation-accuracy
curves; convergence panels with flagged runs; and selected per-class differences.
Show all six inputs and all models, including negative results. Use descriptive
SD/ranges with their units clearly identified; repeated splits are dependent.
Do not claim significance from overlapping/non-overlapping error bars, pool
absolute accuracy across datasets, or rank algorithms by counting wins alone.
A formal inferential analysis would need a dependence-aware, multiplicity-aware
plan before making population claims.

## Organization and execution gates

The implemented workflow preserves existing study folders.
New results use one immutable study ID per dataset/protocol containing its new backbones,
with split and model seed recorded separately in every run. A combined analysis
will reference old and new artifacts by checksums, without copying or renaming
old runs. Save provenance, predictions, histories, flags, tables and plots in
versioned analysis folders. Keep checkpoints on the cluster and compact exports
for the Mac, following the existing transfer workflow.

Full local decoding, channel checks, exact-duplicate checks, local archive
comparisons and official DTD partition checks are complete. UIUC originals have
been acquired directly from the author, and the DTD release checksum is verified. Before launching,
verify cluster copies (including the newly acquired UIUC originals) against the
audited hashes using preparation, which freezes the matrix and protocol. Local
model/transform, grayscale parity, resume, transfer and plotting checks passed.
Use the first planned jobs to measure actual per-fit runtime and memory. Any execution batching must preserve the full declared
comparison; do not drop arms or add datasets based on favorable test outcomes.
The current KTH ablation can inform a separately documented future component
study; it does not silently change this both-OFF primary matrix.

## Evidence and references

- [Execution, verification and analysis guide](NATIVE_REPRESENTATION_STUDY.md).
- [Frozen source registry](../configs/native_dataset_sources.json): audited image identity digests and official DTD split hashes.
- [Original UIUC author-hosted archive](https://slazebni.cs.illinois.edu/research/uiuc_texture_dataset.zip).
- [DTD official dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/).
- [DTD release checksum in torchvision](https://raw.githubusercontent.com/pytorch/vision/main/torchvision/datasets/dtd.py).
- Completed study bundles retain original predictions, histories, source snapshots and reference contracts. The large research audit and full source-inspection inventories remain local research artifacts, outside Git.

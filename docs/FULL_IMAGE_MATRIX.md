# UC Merced, 1200Tex and AID full representation studies

Each dataset has 180 independent fits. In array order, indices 0–53 are both OFF, 54–89 circular only, 90–143 BlurPool only, and 144–179 both ON. All three backbones (LP-SpecNet, stock RGB SqueezeNet 1.1, ResNet-18) run all six representations with OFF and BlurPool only. The four polar inputs also run circular only and both ON. Circular padding wraps the angular dimension. Each setting has three initialization seeds (42–44) on one frozen train/validation/test split. This full matrix is the target for future comparisons. Existing datasets have partial component coverage. Reconcile their completed cells before scheduling any backfill.

| Study | RGB model input | Train / validation / test | Primary test set |
|---|---:|---:|---|
| ucmerced_full_rgb_224_v1 | 224 × 224 | 1,260 / 420 / 420 | 419 after removing the test copy of a validation airplane image |
| 1200tex_full_rgb_128_v1 | 128 × 128 | 720 / 240 / 240 patches | 240 patches from 80 held-out leaves |
| aid_full_rgb_224_v1 | 224 × 224 | 6,000 / 2,000 / 2,000 | All 2,000 test scenes |

### AID source and split

The original release contains 10,000 RGB aerial scenes in 30 classes. We use the published TorchGeo-Bench filename lists on a pinned mirror. This is a later stratified 60/20/20 image split, distinct from the original paper's repeated train-ratio experiments. All backbones, transforms, component states and training seeds see exactly the same assignments. Aerial image splits do not establish geographic independence. [Original dataset](https://captain-whu.github.io/AID/) · [Pinned images and split files](https://huggingface.co/datasets/isaaccorley/aid/tree/e6767964e40f567a18eac6e6ca5fce397e4ce411) · [TorchGeo-Bench protocol](https://torchgeo.org/torchgeo-bench/_modules/torchgeo_bench/datasets/aid.html)

AID archive SHA-256 is `79345ef1766e85f7b92cf556c809c4f32ff24228ae71aadf96780f74f48c26a4`. The repository includes [frozen counts, image identities and original list digests](../configs/full_image_sources.json) and the [portable assignment and primary-scoring mask](../configs/partitions/aid_published_v1.csv). Cluster preparation verifies the released archive, extracted image inventory and bytes, decodes RGB pixels, reconstructs the duplicate mask and checks class coverage. 1200Tex preparation also checks that all three windows per leaf share a split. UC Merced and 1200Tex provenance and prior verification are in the [split record](NEXT_DATASETS.md).

Local verification decoded all 10,000 RGB JPEGs at 600 × 600. Each file appeared in exactly one of the three lists, and all 30 classes occurred in every split. The only identical decoded pair was `Industrial/industrial_203.jpg` and `Industrial/industrial_205.jpg`, both in training. The original training weights include both copies. All 2,000 test images survived exact-pixel screening. Geographic and near-duplicate independence remain unverified.

### Training and evaluation

The largest centered square is bilinearly resized to the registered input size before representation extraction. 1200Tex uses its native resolution. Apply one spatial or per-channel Fourier-magnitude representation on its registered grid. Training uses scratch initialization, 300 epochs, Adam at 0.0001, weight decay 0.0001, cosine schedule, batch 32, FP32, and no augmentation. Preparation checks real image tensor shapes and instantiates 36 model/seed/component combinations per dataset, with paired parameter initialization, finite logits and gradients. Native class-balanced accuracy on the frozen primary test set is primary. Save predictions for the full test set and all 13 additional image-space rotations from 0 to 180 degrees at 15-degree intervals. Validation is diagnostic. Score the final epoch.

### Run on Athena

Run the following from the freshly pulled checkout. The download helper resumes a partial archive and checks its SHA-256. On slow connections it can be run again. Existing UC Merced and 1200Tex archives are reused.

```bash
cd /path/to/projects/lp-specnet-thesis
git pull --ff-only
bash slurm/full_image_matrix.sh download-aid
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=02:00:00 \
  --chdir="$PWD" bash slurm/full_image_matrix.sh prepare
```

The helper activates `texture_cnn` for CPU preparation. It extracts each archive into its own `data/<dataset>/full_matrix_source_v1` directory and prepares three versioned studies. Each should print `180 NEW fits`. To finish a partially completed preparation, specify the unprepared dataset as the last argument, for example `prepare aid`. A prepared study is immutable.

```bash
bash slurm/full_image_matrix.sh dry-run
bash slurm/full_image_matrix.sh submit
squeue -r -u "$USER" -o "%.20i %.38j %.2t %.10M %R"
```

Submit once. These are three shared-GPU arrays requesting `shard:1`, four CPUs and up to 180 concurrent tasks per array. Each task requests 12 GiB host RAM for 1200Tex, 16 GiB for UC Merced or 24 GiB for AID. The batch script requests eight hours per fit. Actual GPU availability, memory pressure and duration depend on the shard. Use `LP_MAX_PARALLEL=N` for a lower per-array cap, or append one dataset name to submit just that array. The existing worker activates the training environment. Submission only needs Python to read the frozen job list. The helper loads the cluster environment if the login shell has no Python. Keep the prepared checkout fixed until all three arrays finish. The native worker checks the fingerprint of source code, configs and documentation at startup. A different checkout can be used for unrelated work.

### Outputs and review

Logs appear in `runs/<study>/slurm/%A_%a.{out,err}`. Completed metrics, per-image predictions, training histories and provenance appear in `results/<study>/`. Use the existing compact pack/import tool after completion. Run `python -m lpspecnet.matched_analysis --results results/<study> --analysis-id v1` on the imported results. The analysis produces one component-comparison figure, paired seed-level component differences (including the interaction), and four component folders. Each folder contains tables, confusion counts, native and worst-rotation scores, rotation curves and convergence plots for training, clean training and validation. Seed ranges describe variation on a shared test set. Treat leaf patches from one leaf as related when interpreting uncertainty.

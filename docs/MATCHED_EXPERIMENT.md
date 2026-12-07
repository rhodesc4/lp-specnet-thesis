# Reproducing the thesis experiments

Start with the [installation and CPU checks](../README.md#quick-start). Run commands from the repository root. The study compares three networks on the same held-out examples within each repeat. A fit trains one network on one input with one component setting for one repeat.

## One example · UIUC

Place the original 1,000 grayscale JPEGs (640 × 480) in their class folders under `data/UIUC_original/`. The merged and resized copy has different image hashes. Preparation checks the data and records the splits and source hashes. Keep the same code and files through evaluation.

```bash
STUDY=uiuc_representations_gray_224_v1
DATA="$PWD/data/UIUC_original"
python -m lpspecnet.native_representations prepare \
  --study "$STUDY" --data-root "$DATA" --config configs/native_uiuc_224.json
bash slurm/submit_matched.sh "$STUDY" "$DATA" --dry-run
```

This previews 180 fits (three networks × six representations × ten partitions). Each partition uses 15 training, five validation and 20 test images per class. The training recipe uses 300 epochs from scratch, Adam, cosine decay and no augmentation. The final epoch supplies the reported scores.

The [GPU worker](../slurm/jobs/matched_outex.slurm) assumes Slurm, CUDA, a Miniconda module and a Conda environment named `texture_cnn`. Adapt the worker to your cluster before preparation. Set `LP_CONDA_ENV` to select another Conda environment. To submit, run the same command without `--dry-run`. Use `--indices 0` for a single fit or `LP_MAX_PARALLEL` to limit concurrency.

## Study configurations

Use the same preparation command with the corresponding study ID, file under [configs](../configs/) and data directory. The two Outex rows marked *matched* use `python -m lpspecnet.matched prepare` instead. Keep the IDs below so later comparisons can find their controls.

| Dataset | Study ID | Configuration | Input under `data/` |
|---|---|---|---|
| UIUC | `uiuc_representations_gray_224_v1` | `native_uiuc_224.json` | `UIUC_original/` |
| KTH-TIPS2-b | `kth_representations_rgb_224_v1` | `native_kth_224.json` | `KTH-TIPS2-b/` |
| DTD | `dtd_representations_rgb_224_v1` | `native_dtd_224.json` | `dtd/` with images and labels |
| Outex · SqueezeNet, *matched* | `outex_representations_224_v1` | `matched_outex_representations_224.json` | `Outex-TC-00010/` |
| Outex · LP-SpecNet, *matched* | `outex_lpspecnet_representations_224_v1` | `matched_outex_lpspecnet_representations_224.json` | `Outex-TC-00010/` |
| Outex · ResNet-18 | `outex_resnet18_gray_224_v1` | `native_outex_224.json` | `Outex-TC-00010/` |
| EuroSAT | `eurosat_representations_rgb_64_v1` | `native_eurosat_64.json` | [RGB](https://zenodo.org/records/7711810) in `EuroSAT/EuroSAT_RGB/` |
| CIFAR-10 | `cifar10_representations_rgb_32_v1` | `native_cifar10_32.json` | `CIFAR10/cifar-10-batches-bin/` |
| MalwareBazaar | `malware_encodings_components_224_v2` | `native_malware_grouped_224.json` | Parent of `malwarebazaar_full/labels.csv` and `malwarebazaar_full_images/images/` |

Finish both matched Outex studies before preparing ResNet-18, which verifies those controls. KTH holds out one specimen per material. DTD uses ten official partitions with duplicates screened for primary scoring. Outex, EuroSAT and CIFAR-10 use fixed splits with seeds 42–44. MalwareBazaar uses three grouped partitions for the same 3,380 files in both encodings. It requires the original labels and byte images and has no rotation test.

### UC Merced, 1200Tex and AID

The [image study script](../slurm/full_image_matrix.sh) verifies and extracts the archives. Place [UCMerced_LandUse.zip](https://hf.co/datasets/torchgeo/ucmerced/resolve/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/UCMerced_LandUse.zip) in `data/UCMerced/` and [1200Tex.tar](https://scg.ifsc.usp.br/dataset/1200Tex.tar) in `data/1200Tex/`. For AID use `bash slurm/full_image_matrix.sh download-aid`. The script uses the cluster environment described above.

```bash
bash slurm/full_image_matrix.sh prepare ucmerced
bash slurm/full_image_matrix.sh dry-run ucmerced
```

Replace `ucmerced` with `1200tex` or `aid` for the other datasets. Replace `dry-run` with `submit` to launch. Each study contains 180 fits. The three patches of each 1200Tex leaf stay together.

## Component comparisons

UC Merced, 1200Tex, AID and each malware encoding include all applicable settings. Circular padding applies only to the angular axis of polar inputs. BlurPool can also be tested on Cartesian inputs.

For UIUC, KTH and DTD, complete the baselines before preparing the following studies with the same input directories. These add circular padding and BlurPool together on spatial ordinary polar and Fourier log-polar. EuroSAT and CIFAR-10 already include this step.

| Study ID | Configuration |
|---|---|
| `uiuc_polar_components_gray_224_v1` | `native_uiuc_components_224.json` |
| `kth_polar_components_rgb_224_v1` | `native_kth_components_224.json` |
| `dtd_polar_components_rgb_224_v1` | `native_dtd_components_224.json` |

The final 216 fits complete joint coverage on all four polar grids for these five datasets and Outex. The [submission script](../slurm/queue_component_backfill.sh) requires the completed controls and a running or completed AID array. From a separate checkout of the same revision, run `bash slurm/queue_component_backfill.sh /absolute/path/to/original/checkout both-on`. This submits jobs. The other scopes include experiments outside the thesis.

## Check results and generate figures

```bash
python -m lpspecnet.matched status --study "$STUDY"
# Once every fit in the study is complete
python -m lpspecnet.matched_analysis --results "results/$STUDY" --analysis-id v1
```

Logs and checkpoints stay under `runs/<study>/`. Tables, plots and convergence checks go to `results/<study>/analysis/v1/`. Choose a fresh analysis ID to keep earlier versions. To analyze on another machine, pack the completed study, copy the archive there and import it before running the analysis command.

```bash
# Training machine
mkdir -p exports
python tools/transfer_matched.py pack --study "$STUDY" --output "exports/$STUDY.tar.gz"
# Analysis machine, with the same STUDY variable and archive in incoming/
python tools/transfer_matched.py import --archive "incoming/$STUDY.tar.gz"
```

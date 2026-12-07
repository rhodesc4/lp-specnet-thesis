# Next dataset candidates — 6 November 2026

UC Merced, 1200Tex and AID use the [full RGB matrix and Athena run guide](FULL_IMAGE_MATRIX.md). RESISC45 and FMD remain download-only. The original candidate list and verification record follow.

| Dataset | Source scope | Why add it | Split plan to verify before training |
|---|---|---|---|
| UC Merced Land Use | 2,100 RGB aerial images, 21 classes, nominally 256×256 | Small, established land-use scene task; finer structure than EuroSAT | Prefer published image lists used by TorchGeo rather than an ad-hoc random split. Image split is not geographic holdout. |
| NWPU-RESISC45 | 31,500 RGB images, 45 classes, 256×256, Google Earth imagery | Larger, more varied remote-sensing scene task | Prefer published TorchGeo image split; check exact duplicates and label consistency. Not automatically geographically independent. |
| Flickr Material Database (FMD) | 1,000 color photographs, 10 material classes | Diverse real-world material appearance | Freeze paired partitions before outcomes; use original photos, not provided ROI masks as images. Verify source/duplicate metadata first. |
| 1200Tex | 1,200 128×128 leaf texture patches, 20 classes, from 400 leaves | Biological microtexture rather than whole scenes or general material photos | Three patches per source leaf must stay together. Verify leaf identity mapping from original filenames/metadata before authorizing splits. Check actual color channels; keep RGB if present. |

FMD and 1200Tex are explicitly listed in [Chaotic Contrastive Learning for Robust Texture Classification](https://arxiv.org/html/2605.05012v1), section 4.1. That paper is a dataset pointer, not our protocol or a numerically fair baseline: its method uses pretraining and a different ensemble/training design. Its dataset descriptions contain inconsistencies (e.g. "four" before six listed datasets and incorrect GTOS expansion). Use original dataset documentation for counts and grouping.

Primary sources:

- [UC Merced lab](https://vision.ucmerced.edu/datasets/) and [TorchGeo source with pinned archive/split hashes](https://raw.githubusercontent.com/microsoft/torchgeo/main/torchgeo/datasets/ucmerced.py).
- [NWPU author's dataset page](https://gcheng-nwpu.github.io/#Datasets) and [TorchGeo source with pinned archive/split URLs](https://raw.githubusercontent.com/microsoft/torchgeo/main/torchgeo/datasets/resisc45.py).
- [FMD authors](https://people.csail.mit.edu/lavanya/fmd.html).
- [1200Tex authors](https://scg.ifsc.usp.br/dataset/1200Tex.php), explicitly documenting three patches per leaf.

UC Merced is aerial, not a satellite sensor dataset. Label the family "remote-sensing scene classification." NWPU imagery also should not be described as one calibrated satellite product. Recommend 224×224 model input for the two nominally 256² datasets and FMD; preserve native 128² for 1200Tex if verification confirms this. These are proposed sizes, not frozen configurations.

## Download on Athena

After pulling this repository, request a CPU allocation (downloads/archive checks only):

```bash
cd /path/to/projects/lp-specnet-thesis
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=4G --time=04:00:00 --chdir="$PWD" --pty bash
bash slurm/download_next_datasets.sh
exit
```

No Python environment is needed for this shell download script. It uses curl, sha256sum, unzip and tar, does not install packages, does not overwrite complete archives, and saves source URLs/local checksums next to the archives. Interrupted `.part` downloads resume. UC Merced and RESISC45 use commit-pinned mirrors and checksums published by TorchGeo. FMD/1200Tex use author download links with archive structure checks; their local checksums record what arrived but are not independent authoritative verification. If a source fails, stop and inspect rather than substitute a differently processed copy. These URLs were obtained from primary project pages; complete archives were not downloaded in this local setup.

Archives are expected under `data/UCMerced`, `data/RESISC45`, `data/FMD`, and `data/1200Tex`. Do not random-split 1200Tex patches. See the verified partitions below for UC Merced and 1200Tex.

## Verified image partitions (7 November 2026)

Split assignments are frozen in [UC Merced](../configs/partitions/ucmerced_published_v1.csv) and [1200Tex](../configs/partitions/1200tex_leaf_v1.csv). Paths are relative to the archive root. This check decoded both public archives on the Mac. To confirm the copies on Athena, pull these files and run the following from the cluster project root:

```bash
sha256sum -c configs/partitions/ucmerced_1200tex_v1.sha256
```

This reads both archives and both manifests without extracting them. All four entries must say `OK`.

**UC Merced.** The ZIP digest and the three original filename-list digests match the [TorchGeo dataset definition](https://raw.githubusercontent.com/microsoft/torchgeo/main/torchgeo/datasets/ucmerced.py). The lists came from [the pinned release](https://huggingface.co/datasets/torchgeo/ucmerced/tree/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a). Each of the 2,100 TIFFs occurs in exactly one list. Train, validation and test contain 1,260, 420 and 420 images, with all 21 classes represented in each. Class proportions vary by split. All images decoded as RGB. Only 2,056 images are exactly 256 by 256. The lists specify an image-level holdout and do not establish geographic independence.

One pair has identical decoded pixels: validation image `airplane02.tif` and test image `airplane01.tif`. Preserve both published assignments and save predictions on all 420 test images. For primary scoring use the 419 rows marked `primary_test=1`, in keeping with the DTD duplicate-screening protocol. The other test row remains available for the full published-split metric. There are no other exact pixel duplicates. Near duplicates and geographic overlap were not assessed.

**1200Tex.** The [source lab](https://scg.ifsc.usp.br/dataset/1200Tex.php) documents three windows per leaf. The TAR contains 1,200 RGB PNGs of 128 by 128 pixels plus 1,200 AppleDouble metadata sidecars (ignored). The archive basename before the final `_wNN.png` gives the class-qualified leaf ID. Every one of 400 such IDs has exactly windows 01, 02 and 03. Each class has 20 leaves. No two patches have identical decoded pixels.

The study-defined split uses 12 training, four validation and four test leaves per class. Within each class sort the leaf IDs by the SHA-256 of the ASCII string `1200tex-v1/42/<leaf_id>`, ascending, then assign the first 12, next four and last four respectively. Assign all three windows by lookup of the leaf ID. The CSV contains 720/240/240 patches from 240/80/80 leaves with zero shared leaf IDs across splits. Future training seeds reuse this manifest. The archive digest is our fingerprint of the author-hosted file, rather than a checksum published by the authors.

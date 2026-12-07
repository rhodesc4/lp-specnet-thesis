# Historical texture experiments

This is the earlier README, preserved as a reference. Its run-history and cache-provenance claims were not independently verified. Use [the matched study guide](MATCHED_EXPERIMENT.md) for new experiments. Commands below assume the repository root.

# LP-SpecNet

Research code for texture classification using log-polar FFT spectra and handcrafted spectral statistics. The repository contains the LP-SpecNet training code, dataset loaders, comparison models, and commands used for the main paper experiments.

Paper title and citation will be added later.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

The E(2)-steerable baseline has one additional dependency:

```bash
pip install --no-deps escnn==1.0.11
```

Do not install `lie_learn` or `py3nj`; the equivariant trainer includes the compatibility shims it needs.

## Repository structure

```text
LP-SpecNet/
├── src/lpspecnet/    Core package: models, dataset loaders, FFT preprocessing,
│                     spectral features, and KTH training code
├── experiments/      Training entry points for each dataset and baseline
├── reproduce/        Commands used for the main paper tables
├── cache/            Portable KTH spectral-feature cache
├── tools/            Data preparation, result summarization, and analysis utilities
├── figures/          Scripts used to generate paper figures
├── results/          Curated result JSON files
└── docs/             Additional implementation notes
```

The main model is in `src/lpspecnet/models/lpspecnet.py`. Dataset specific loading code is under `src/lpspecnet/data/`, and spectral preprocessing is under `src/lpspecnet/features/`.

## Datasets

Datasets are not included in this repository. Download each from the source listed below.

| Dataset | Source | Expected folder |
|---|---|---|
| KTH-TIPS2-b | [KTH-TIPS download page](https://www.csc.kth.se/cvap/databases/kth-tips/download.html) — choose KTH-TIPS2-b | `KTH-TIPS2-b/` |
| UIUCTex | [Textures-Dataset re-host](https://github.com/abin24/Textures-Dataset) — use its Google Drive link, then follow the steps below | `UIUCTex_merged/` |
| Outex TC10 | [Extended Outex](https://color.univ-lille.fr/datasets/extended-outex) — use the first download, `Outex_TC_00010-r` | `Outex-TC-00010/` |
| DTD | [Describable Textures Dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/) — choose “Download dataset” | `dtd/` |

After downloading and preparing the data, the expected layout is:

```text
data/
├── KTH-TIPS2-b/
│   └── <material>/sample_<a-d>/<images>
├── UIUCTex_merged/
│   └── <class>/<images>
├── Outex-TC-00010/
│   ├── images/
│   └── classes.txt, train.txt, test.txt, defs.txt
└── dtd/
    ├── images/<class>/<images>
    └── labels/{train,val,test}1.txt ... {train,val,test}10.txt
```

Pass the individual dataset directory to `--data_root`. The reproduction scripts instead accept a shared `DATA_ROOT` containing all four directories.

### UIUCTex preparation

The original UIUCTex download links are no longer available, so this project uses the Google Drive archive linked from the [Textures-Dataset repository](https://github.com/abin24/Textures-Dataset). That archive also contains KTH and Kylberg data, remove those portions and keep only the 25 UIUCTex classes.

The UIUCTex data is divided between `train/` and `valid/`. In the downloaded archive, the parent directory is spelled `Splited`, keep that spelling when setting `src_root` near the top of `tools/merge_UIUC_data.py`. From the repository root, run:

```bash
python tools/merge_UIUC_data.py
```

The script combines `train/` and `valid/` into `UIUCTex_merged/`, prefixes filenames with their original split to avoid collisions, and prints the resulting class counts. Before training, verify that it reports 25 classes, 40 images per class, and 1,000 images total.

## Usage

Run one LP-SpecNet configuration on KTH-TIPS2-b:

```bash
python experiments/train_kth.py \
    --data_root /path/to/KTH-TIPS2-b \
    --fft_mode logpolar \
    --use_dsp \
    --circular \
    --blurpool \
    --dsp_cache cache/dsp_features.json \
    --aug_mode norot
```

Use `--help` on any experiment script for the full option list. Training outputs are written below `plots/` by default.

## DSP feature cache

`cache/dsp_features.json` is the exact KTH cache used by the paper runs. Its keys are relative to the KTH dataset root, so it can be used on another machine without editing paths. If it is missing, the loader computes the same clean-image features during loading, which is slower.

To regenerate it:

```bash
python -u -m lpspecnet.features.dsp \
    --data_root /path/to/KTH-TIPS2-b \
    --output cache/dsp_features.json
```

UIUCTex and DTD build their feature caches automatically when needed.

## Reproducing the main results

```bash
DATA_ROOT=/path/to/data bash reproduce/master_ablation.sh
```

| Paper results | Script |
|---|---|
| Master ablation table | `reproduce/master_ablation.sh` |
| Standard and lightweight baselines | `reproduce/baselines_resnet.sh` |
| E(2)-Steerable and RIC baselines | `reproduce/baselines_equivariant.sh` |

See `reproduce/README.md` for fit counts, expected JSON outputs, and protocol notes. Checkpoints and datasets are not hosted in this repository.

## Citation

Citation information will be added when the paper is available.

# Reproduction scripts

These scripts contain the training commands used for the main paper tables. Cluster-specific SLURM settings and scratch staging have been removed.

Run them from the repository root after installing the package:

```bash
pip install -e .
DATA_ROOT=/path/to/datasets bash reproduce/master_ablation.sh
```

`DATA_ROOT` should contain:

```text
datasets/
├── KTH-TIPS2-b/
├── UIUCTex_merged/
├── Outex-TC-00010/
└── dtd/
```

The scripts execute jobs sequentially. To run jobs separately or through another scheduler, copy individual commands without changing their arguments.

| Paper table | Script | Fits | Expected output |
|---|---|---:|---|
| Master ablation | `master_ablation.sh` | 1,540 | JSON files below `plots/` |
| Combined model comparison | `baselines_resnet.sh` | 468 intended | `plots/*/results_*_spectrum*.json` |
| Combined model comparison | `baselines_equivariant.sh` | 220 | `results_equivariant/results_*.json` |

The fit protocols are 5 seeds × 4 folds for KTH, 5 seeds × 10 splits for UIUCTex, 3 seeds × 10 official splits for DTD, and 10 seeds for Outex. The conventional Outex source jobs use 5 seeds. Seeds begin at the trainer's default of zero and are derived deterministically for each fold or split.

The SLURM walltime requests give upper bounds of roughly 818 GPU-hours for the master ablation, 168 GPU-hours for the conventional baselines, and 88 GPU-hours for the equivariant baselines. Actual runtime depends on the GPU and storage setup.

For the equivariant models, install escnn separately:

```bash
pip install --no-deps escnn==1.0.11
```

Do not install `lie_learn` or `py3nj`; the trainer supplies the required compatibility shims.

## Notes

KTH uses the committed `cache/dsp_features.json`. UIUCTex and DTD build their caches automatically. The KTH cache contains clean image features and can be regenerated with:

```bash
python -u -m lpspecnet.features.dsp \
    --data_root "$DATA_ROOT/KTH-TIPS2-b" \
    --output cache/dsp_features.json
```

If the KTH cache is unavailable, the dataset extracts the same features from the clean images during loading, but more slowly. Outex uses the 10-seed checkpoint reruns and intentionally applies no augmentation because rotation is part of the benchmark.

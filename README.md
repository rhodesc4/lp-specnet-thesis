# LP-SpecNet

Research code for Christopher Rhodes's master's thesis at Virginia Commonwealth University, *Spatial and Fourier Representations for Image Classification: The Role of Dataset and Network Architecture*.

The study compares spatial intensities and Fourier magnitude on Cartesian, ordinary polar and log-polar grids. LP-SpecNet, SqueezeNet 1.1 and ResNet-18 use matched training budgets and held-out examples within each comparison. The 1,890 fits cover nine image datasets and two encodings of the same MalwareBazaar files.

## Selected findings

With circular padding and BlurPool disabled, all three networks favored spatial ordinary polar on the original AID scenes and spatial Cartesian on CIFAR-10. Across the nine image datasets and three networks, ranking by worst-angle balanced accuracy changed the leading input in **15 of 27** cases. All 27 worst-angle leaders used a polar grid.

For example, SqueezeNet on 1200Tex traded accuracy on the original leaf patches for better performance under rotation.

| Fourier input | Original images | Worst tested angle |
|---|---:|---:|
| Ordinary polar | 79.86% | 36.53% |
| Log-polar | 75.83% | 70.83% |

Scores are mean balanced accuracies. Each fit contributes its lowest score over 13 digital rotations from 0° to 180° in 15° steps. These findings describe the tested images and training recipe.

## Quick start

Use Python 3.10 or newer in a fresh environment. Clone the repository, install the package and run the CPU checks with synthetic inputs. No dataset download is needed.

```bash
git clone https://github.com/rhodesc4/lp-specnet-thesis.git
cd lp-specnet-thesis
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -p 'test_native_representations.py' -v
```

## Reproducing the experiments

Obtain each dataset separately. Choose a guide below for the source, partitions and training commands. Replace example paths and Slurm settings with your own. The dated guides describe individual experiments at the time they ran.

- [Outex, KTH-TIPS2-b, UIUC and DTD](docs/NATIVE_REPRESENTATION_STUDY.md) · [EuroSAT](docs/EUROSAT_RGB_64.md) · [CIFAR-10](docs/CIFAR10_RGB_32.md)
- [1200Tex, UC Merced and AID](docs/FULL_IMAGE_MATRIX.md) · [MalwareBazaar grouped splits](docs/MALWARE_GROUPED_MATRIX.md)
- [Component comparisons and Slurm jobs](slurm/README.md) · [Transfer and analysis](tools/README.md)

Study configurations live in `configs/`. Training writes logs and checkpoints to `runs/` and predictions, metrics and plots to `results/`. Use the same checkout from preparation through evaluation because each study records source hashes. Datasets, trained weights and individual predictions are excluded from this repository.

# Tools

The current matched-study workflow uses:

- `python -m lpspecnet.matched`: freeze study inputs, train/resume, evaluate, status.
- `python tools/transfer_matched.py`: pack compact predicted classes, provenance
  and logs without checkpoints, or import the archive. Current analyses are
  unchanged. Use `--keep-logits --include-checkpoints` for a full backup; cluster
  originals are never modified.
- `python -m lpspecnet.matched_analysis`: validate paired runs and generate tables/figures.

Earlier `summarize_results.py`, `merge_UIUC_data.py`, `main.py`, `run.py`, and
`scan_rgb.py` belong to the historical texture workflow. They are preserved for
reference and are not called by the matched-study pipeline. This avoids changing
old experiment semantics while giving new work one documented entry point.

The [SqueezeNet ablation](../docs/SQUEEZENET_ABLATION.md) uses these same three
entry points. `matched_analysis` detects its registered protocol and writes
convergence checks, paired component effects and figures to its own analysis
folder. Historical checkpoint/rotation diagnostic scripts are not used.

The [12-fit training check and timing study](../docs/TRAINING_CHECK_AND_TIMING.md)
use the same pack/import and analysis commands. `lpspecnet.training_check select`
freezes validation-only LR selection after six pilots. `lpspecnet.inference_timing`
prepares and runs a separate frozen-checkpoint benchmark. Timing bundles carry
scalar samples, profiles and source provenance without checkpoint tensors.

The completed four-dataset baseline overview uses:

```bash
python tools/plot_representation_backbones.py --native-matrix --analysis-id v2
```

This validates all 486 cells, including the 36 frozen Outex controls, and writes
PNG/PDF and CSV outputs under `results/comparisons/six_representations_backbones_224/v2/`.
KTH/DTD are RGB; UIUC/Outex are grayscale. All components are OFF. Existing
analysis IDs refuse overwrite; the default mode retains the legacy two-backbone
Outex/grayscale-KTH comparison. Component-package plots stay in their own study folders.

### Advisor overview across datasets

`make_advisor_overview.py` validates the completed main matrix and saves a dedicated
`results/advisor_overview/<analysis-id>/` folder with native and rotation winner
figures, paired SP/FLP component gains, Markdown tables, CSVs and source identities.
Defaults to Outex, KTH RGB, original UIUC, DTD and EuroSAT (702 unique fits).
Use `--analysis-id v4 --include-cifar10` after all 72 CIFAR fits are imported/reviewed;
incomplete inputs and existing output versions are rejected. Highest observed means
are descriptive, and the combined package is not an isolated BlurPool effect.

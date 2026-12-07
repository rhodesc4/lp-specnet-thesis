# Matched study cluster jobs

Use [the complete workflow guide](../docs/MATCHED_EXPERIMENT.md).

- `submit_matched.sh` validates the frozen job indices, previews submissions with
  `--dry-run`, and records array IDs. Default maximum concurrency: two tasks.
- `jobs/matched_outex.slurm` runs one registered fit per array task, with the
  GPU/environment defaults taken from the supplied malware project.
- Scheduler logs go to `runs/<study>/slurm/`, beside the study provenance.

No GPU job has been submitted by the setup process. Local tests use synthetic
fixtures and a fake scheduler to check submission behavior without cluster access.

For the [224×224 SqueezeNet ablation](../docs/SQUEEZENET_ABLATION.md), prepare
`outex_squeezenet_224_v1` on a CPU node, then submit with
`LP_MAX_PARALLEL=24 bash slurm/submit_matched.sh outex_squeezenet_224_v1 "$DATA_ROOT"`.
The frozen 24-job manifest expands to array `0-23%24`; the shared worker and
resource defaults are unchanged. No additional convergence jobs are needed.

For the [training check and inference timing](../docs/TRAINING_CHECK_AND_TIMING.md):

- `submit_training_check.sh` queues six pilots using the shared GPU worker,
  `jobs/select_training_check.slurm` after all pilots succeed, and six final
  fits after selection succeeds. Default concurrency is six within each stage.
- `submit_inference_timing.sh` queues `jobs/inference_timing.slurm`: one exclusive
  GPU allocation that times the eight original seed-42 variants sequentially.
- Both wrappers support `--dry-run`, record job IDs and reject duplicate initial
  submissions. See the guide for targeted recovery without adding fits.

For the [360-fit malware matrix V2](../docs/MALWARE_GROUPED_MATRIX.md), use
`LP_GRES=shard:1 LP_CPUS=4 LP_MEM=8G LP_MAX_PARALLEL=360` with
`submit_matched.sh`. These resource options also work for other matched studies;
older commands keep the default whole GPU / eight CPUs / 32 GiB. Shared GPU
wall times are not inference benchmarks. `download_next_datasets.sh` downloads
and checks the four archives in [the dataset guide](../docs/NEXT_DATASETS.md),
without extracting them or creating training splits.

### Completing the six earlier component studies

Run `bash slurm/queue_component_backfill.sh "$PROJECT" both-on` from a separate pinned checkout on Athena. Set `PROJECT` to the original lp-specnet-thesis checkout that holds the completed inputs, runs and results. CPU preparation uses the source image path recorded by each dataset's original fits. The shared-GPU arrays wait for preparation and the end of the AID array. Each dataset gets its own study named `<dataset>_polar_both_on_<color>_<size>_v1`. Submission receipts and Slurm logs are under `runs/component_backfill_queue_both_on_v1/<dataset>/`.

| Scope | Outex | KTH RGB | UIUC | DTD | EuroSAT | CIFAR-10 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| `both-on` | 36 | 24 | 60 | 60 | 18 | 18 | 216 |
| `singles` after both-on completes | 90 | 120 | 300 | 300 | 90 | 90 | 990 |
| `full` from the original controls | 126 | 144 | 360 | 360 | 108 | 108 | 1,206 |

The staged workflow reuses the completed both-on runs when preparing the singles. Each scope records its submission IDs so repeating the same command prints the existing IDs. Check the preparation logs and Slurm accounting if a submitted job later fails.

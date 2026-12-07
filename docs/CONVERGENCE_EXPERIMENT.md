# Bounded Outex convergence check

This is Direction 1 / Gate 4 of the forensic audit: resolve convergence before support controls or independent KTH confirmation. The question is whether the Fourier LP advantage survives a longer matched optimization budget. This is a pilot follow-up, not independent confirmation.

- Original study: `outex_lp_v1`, untouched checkpoints and registered outputs.
- New study: `outex_lp_150_v1`: only spatial LP and Fourier LP, seeds 42/43/44, six fresh fits, 150 epochs with cosine decay over all 150 epochs. Everything else matches `configs/matched_outex.json`.
- Each epoch records ordinary training metrics and a separate evaluation-mode pass over training images. Dropout is off for that pass; batch-normalization statistics and optimizer state are unchanged. No test-based epoch selection. Final held-out evaluation uses the same registered grid.
- Existing-checkpoint diagnostic: six old LP checkpoints, training images only, one GPU job. It verifies checkpoint/data hashes and runs with the original archived source in a separate process. Outputs are CSV, provenance, evaluator source and checksums; no checkpoint copies or large score arrays.
- Training diagnostic curves are produced automatically by the normal analyzer as `training_eval_curves.png` and `.pdf`, alongside the original plots.

Do not change/pull source after preparing the new study until jobs finish. Do not resume the 50-epoch study as a substitute for this fresh 150-epoch schedule.

## Pull and prepare on cluster

From your cluster repository, after the original jobs finish:

```bash
git pull --ff-only
srun --partition=cpu --nodes=1 --ntasks=1 --cpus-per-task=1 \
  --mem=4G --time=00:30:00 --chdir="$PWD" --pty bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python -m lpspecnet.matched prepare --study outex_lp_150_v1 \
  --data-root "$PWD/data/Outex-TC-00010" \
  --config configs/matched_outex_150.json
exit
```

`exit` leaves the CPU allocation. Preparation refuses an existing study; do not rerun it if it already succeeded.

## Submit both workloads together

Back in the repository on the login node:

```bash
module load miniconda3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate texture_cnn
mkdir -p runs/outex_lp_v1/slurm
sbatch --job-name=lp_train_eval --chdir="$PWD" \
  --output="$PWD/runs/outex_lp_v1/slurm/train_eval_%j.out" \
  --error="$PWD/runs/outex_lp_v1/slurm/train_eval_%j.err" \
  slurm/jobs/evaluate_training_checkpoints.slurm \
  "$PWD" outex_lp_v1 "$PWD/data/Outex-TC-00010" \
  "$PWD/results/outex_lp_v1/checkpoint_evaluation/v1"
LP_MAX_PARALLEL=6 bash slurm/submit_matched.sh \
  outex_lp_150_v1 "$PWD/data/Outex-TC-00010"
squeue -r -u "$USER"
```

This requests up to seven GPUs simultaneously: six independent training jobs and one short evaluation job processing all six old checkpoints. Actual start times depend on resources. The evaluator refuses an existing output folder; if a diagnostic fails, inspect its logs and use a new output ID such as `v2` for a retry. Training uses the existing explicit `--resume --indices ...` workflow for interrupted jobs.

## Transfer after successful completion

On the cluster:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python tools/transfer_matched.py pack --study outex_lp_150_v1 \
  --output exports/outex_lp_150_v1_compact.tar.gz
```

On your Mac, substitute your actual cluster login and absolute project path below:

```bash
cd "/path/to/lp-specnet-thesis"
mkdir -p incoming results/outex_lp_v1/checkpoint_evaluation
scp YOUR_CLUSTER_LOGIN:/absolute/project/path/exports/outex_lp_150_v1_compact.tar.gz incoming/
scp -r YOUR_CLUSTER_LOGIN:/absolute/project/path/results/outex_lp_v1/checkpoint_evaluation/v1 \
  results/outex_lp_v1/checkpoint_evaluation/
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python tools/transfer_matched.py import --archive incoming/outex_lp_150_v1_compact.tar.gz
python -m lpspecnet.matched_analysis --results results/outex_lp_150_v1 --analysis-id v1
```

Use a local Python environment with the project dependencies. Transfer the checkpoint diagnostic only once into a new destination ID; do not merge an existing diagnostic directory. Check `complete.json` exists before transferring. The new study archive still excludes checkpoints and compacts predictions by default.

## Decision after this fixed budget

Inspect evaluation-mode training loss/accuracy, late-epoch trends and seed variation before interpreting test differences. Training accuracy is not a validation metric or proof of generalization. A 150-epoch budget does not guarantee convergence. If unresolved, record the limitation and decide explicitly rather than silently extending the sweep.

Retain the audit's primary endpoint: minimum balanced accuracy across the registered physical grid; practical target +2 percentage points, native accuracy loss no more than 1 point. A positive interval on independent confirmation is still required. Do not replace this endpoint with native accuracy because it looks stronger. If the gain disappears, narrow the claim to fixed-budget optimization behavior. If a credible gain survives convergence, the next conditional step is the single support/weighting control, followed by KTH confirmation. No fusion or architecture search is authorized by this protocol.

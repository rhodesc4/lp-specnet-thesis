# Runs (local / cluster artifacts)

One immutable study directory per prepared experiment. Contains frozen protocol,
data manifest, job list, source hashes, scheduler logs, training history, statuses,
and resumable checkpoints. See the [experiment guide](../docs/MATCHED_EXPERIMENT.md).

Contents other than this README are ignored by Git. Use the transfer tool to
archive both runs and results; do not commit large or machine-specific artifacts.

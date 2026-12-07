#!/usr/bin/env bash
# Queue six pilots, validation-only selection, then six dependent final fits.
set -euo pipefail
[[ $# -ge 2 && $# -le 3 ]] || { echo 'Usage: bash slurm/submit_training_check.sh STUDY DATA_ROOT [--dry-run]' >&2; exit 2; }
study=$1
data_root=$2
dry=${3:-}
[[ -z "$dry" || "$dry" == --dry-run ]] || exit 2
[[ "$study" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || exit 2
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
data_root=$(cd "$data_root" && pwd)
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
python - "$study" <<'PY'
from pathlib import Path
import sys
from lpspecnet import matched as m
study=sys.argv[1];root=Path('runs')/study
protocol=m.read_json(root/'protocol.json')
if protocol['config'].get('experiment')!='outex_training_check_v1':raise SystemExit('Not a training-check study')
jobs=m.read_json(root/'jobs.json')
if jobs!=m.study_jobs(protocol['config']) or len(jobs)!=12:raise SystemExit('Invalid job manifest')
if m.digest(m.canonical(m.source_manifest()))!=protocol['source_sha256']:raise SystemExit('Source changed after preparation')
if any((root/j['run_id']).exists() for j in jobs):raise SystemExit('A fit already started; use targeted recovery in the guide, not a fresh pipeline submission')
PY
concurrency=${LP_MAX_PARALLEL:-6}
[[ "$concurrency" =~ ^[1-9][0-9]*$ ]] || exit 2
common=(--parsable --chdir="$project_root" --output="$project_root/runs/$study/slurm/%A_%a.out" --error="$project_root/runs/$study/slurm/%A_%a.err")
gpu=(--partition=gpu)
if [[ -n "${LP_EXCLUDE:-}" ]]; then gpu+=(--exclude="$LP_EXCLUDE"); fi
if [[ "$dry" == --dry-run ]]; then
  printf '%q ' sbatch "${common[@]}" "${gpu[@]}" --array="0-5%$concurrency" "$project_root/slurm/jobs/matched_outex.slurm" "$project_root" "$study" "$data_root" false; printf '\n'
  printf '%q ' sbatch "${common[@]}" --dependency=afterok:PILOT_ID "$project_root/slurm/jobs/select_training_check.slurm" "$project_root" "$study"; printf '\n'
  printf '%q ' sbatch "${common[@]}" "${gpu[@]}" --array="6-11%$concurrency" --dependency=afterok:SELECT_ID "$project_root/slurm/jobs/matched_outex.slurm" "$project_root" "$study" "$data_root" false; printf '\n'
  exit 0
fi
mkdir -p "runs/$study/slurm"
# An exclusive marker prevents double submission, including while jobs are queued.
(set -o noclobber; : > "runs/$study/pipeline_submission.tsv") || { echo 'Pipeline already submitted; inspect pipeline_submission.tsv and the guide.' >&2; exit 2; }
pilot=$(sbatch "${common[@]}" "${gpu[@]}" --job-name=lp_check_pilot --array="0-5%$concurrency" "$project_root/slurm/jobs/matched_outex.slurm" "$project_root" "$study" "$data_root" false)
pilot=${pilot%%;*}
printf 'pilot\t%s\n' "$pilot" >> "runs/$study/pipeline_submission.tsv"
selection=$(sbatch "${common[@]}" --job-name=lp_check_select --dependency="afterok:$pilot" "$project_root/slurm/jobs/select_training_check.slurm" "$project_root" "$study")
selection=${selection%%;*}
printf 'selection\t%s\n' "$selection" >> "runs/$study/pipeline_submission.tsv"
final=$(sbatch "${common[@]}" "${gpu[@]}" --job-name=lp_check_final --array="6-11%$concurrency" --dependency="afterok:$selection" "$project_root/slurm/jobs/matched_outex.slurm" "$project_root" "$study" "$data_root" false)
final=${final%%;*}
printf 'final\t%s\n' "$final" >> "runs/$study/pipeline_submission.tsv"
echo "Queued pilot array $pilot -> CPU selection $selection -> final array $final; six fits per stage."

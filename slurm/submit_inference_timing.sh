#!/usr/bin/env bash
set -euo pipefail
[[ $# -ge 2 && $# -le 3 ]] || { echo 'Usage: bash slurm/submit_inference_timing.sh STUDY DATA_ROOT [--dry-run]' >&2; exit 2; }
study=$1
data_root=$2
dry=${3:-}
[[ -z "$dry" || "$dry" == --dry-run ]] || exit 2
[[ "$study" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || exit 2
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
data_root=$(cd "$data_root" && pwd)
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
timing_hours=$(python - "$study" <<'PY'
from pathlib import Path
import sys
from lpspecnet import matched as m
root=Path('runs')/sys.argv[1];protocol=m.read_json(root/'protocol.json')
if protocol.get('kind')!='inference_timing':raise SystemExit('Not a timing study')
if m.digest(m.canonical(m.source_manifest()))!=protocol['source_sha256']:raise SystemExit('Source changed after preparation')
if (root/'benchmark').exists():raise SystemExit('Timing already started; preserve it and use a new timing study ID for a retry')
print(8 if protocol.get('config',{}).get('optimization') else 2)
PY
)
args=(--parsable --time="${timing_hours}:00:00" --job-name=lp_timing --chdir="$project_root" --output="$project_root/runs/$study/slurm/%j.out" --error="$project_root/runs/$study/slurm/%j.err")
if [[ -n "${LP_EXCLUDE:-}" ]]; then args+=(--exclude="$LP_EXCLUDE"); fi
args+=("$project_root/slurm/jobs/inference_timing.slurm" "$project_root" "$study" "$data_root")
if [[ "$dry" == --dry-run ]]; then printf '%q ' sbatch "${args[@]}"; printf '\n'; exit 0; fi
mkdir -p "runs/$study/slurm"
(set -o noclobber; : > "runs/$study/timing_submission.tsv") || { echo 'Timing already submitted; inspect timing_submission.tsv.' >&2; exit 2; }
job=$(sbatch "${args[@]}")
printf '%s\n' "$job" >> "runs/$study/timing_submission.tsv"
echo "Submitted exclusive timing job $job; all registered execution variants measured sequentially."

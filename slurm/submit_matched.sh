#!/usr/bin/env bash
# Submit a frozen study; --dry-run never contacts Slurm or creates logs.
set -euo pipefail
if [[ $# -lt 2 ]]; then
  echo 'Usage: bash slurm/submit_matched.sh STUDY DATA_ROOT [--dry-run] [--resume] [--indices 0,2-5]' >&2; exit 2
fi
study=$1
data_root=$2
shift 2
dry=false
resume=false
indices=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) dry=true; shift ;;
    --resume) resume=true; shift ;;
    --indices) [[ $# -ge 2 ]] || exit 2; indices=$2; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ "$study" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || { echo 'Invalid study name' >&2; exit 2; }
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
[[ -d "$data_root" ]] || { echo 'Dataset directory missing' >&2; exit 2; }
data_root=$(cd "$data_root" && pwd)
[[ -f "runs/$study/jobs.json" ]] || { echo 'Prepare the study first; see docs/MATCHED_EXPERIMENT.md.' >&2; exit 2; }
indices=$(python - "$study" "$indices" "$resume" <<'PY'
import json,re,sys
from pathlib import Path
jobs=json.loads((Path('runs')/sys.argv[1]/'jobs.json').read_text())
spec=sys.argv[2] or f'0-{len(jobs)-1}'
if not re.fullmatch(r'\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*',spec):raise SystemExit('Invalid array indices')
seen=set()
for part in spec.split(','):
    values=list(map(int,part.split('-')))
    lo,hi=values[0],values[-1]
    if not 0<=lo<=hi<len(jobs):raise SystemExit('Array indices outside job manifest')
    for value in range(lo,hi+1):
        if value in seen:raise SystemExit('Duplicate array index')
        seen.add(value)
for value in seen:
    directory=Path('runs')/sys.argv[1]/jobs[value]['run_id']
    status=directory/'status.json'
    if status.exists() and json.loads(status.read_text())['state']=='complete':raise SystemExit(f'Job {value} already complete; select only unfinished indices.')
    if directory.exists() and sys.argv[3]!='true':raise SystemExit(f'Job {value} already started; inspect it and use --resume.')
print(spec)
PY
)
concurrency=${LP_MAX_PARALLEL:-2}
[[ "$concurrency" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid LP_MAX_PARALLEL' >&2; exit 2; }
gres=${LP_GRES:-gpu:1}
[[ "$gres" =~ ^(gpu|shard):[1-9][0-9]*$ ]] || { echo 'LP_GRES must be gpu:N or shard:N' >&2; exit 2; }
cpus=${LP_CPUS:-8}
[[ "$cpus" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid LP_CPUS' >&2; exit 2; }
memory=${LP_MEM:-32G}
[[ "$memory" =~ ^[1-9][0-9]*[MG]$ ]] || { echo 'LP_MEM must be a positive M/G allocation' >&2; exit 2; }
args=(--gres="$gres" --cpus-per-task="$cpus" --mem="$memory" --parsable --array="$indices%$concurrency" --job-name="lp_${study}" --chdir="$project_root"
  --output="$project_root/runs/$study/slurm/%A_%a.out"
  --error="$project_root/runs/$study/slurm/%A_%a.err")
if [[ -n "${LP_EXCLUDE:-}" ]]; then args+=(--exclude="$LP_EXCLUDE"); fi
args+=("$project_root/slurm/jobs/matched_outex.slurm" "$project_root" "$study" "$data_root" "$resume")
if [[ "$dry" == true ]]; then printf '%q ' sbatch "${args[@]}"; printf '\n'; exit 0; fi
command -v sbatch >/dev/null || { echo 'sbatch unavailable; use --dry-run locally.' >&2; exit 2; }
mkdir -p "runs/$study/slurm"
job_id=$(sbatch "${args[@]}")
printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$job_id" "$indices" "$resume" >> "runs/$study/submissions.tsv"
echo "Submitted array $job_id; indices $indices; max concurrent tasks $concurrency; resource $gres"

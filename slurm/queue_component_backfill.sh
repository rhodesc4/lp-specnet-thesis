#!/usr/bin/env bash
# Submit from a separate, pinned worktree. Store all research outputs in the original project.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
project=$(cd "${1:?Pass the original Athena project directory}" && pwd -P)
if [[ "$project" == "$(pwd -P)" ]]; then
  echo 'Run this from a separate checkout so pending AID tasks keep their frozen source.' >&2
  exit 1
fi
scope=${2:-full}
base="$project/runs/component_backfill_queue"
case "$scope" in
  full) queue="${base}_v1"; counts=(126 144 360 360 108 108); job_prefix=remaining ;;
  both-on) queue="${base}_both_on_v1"; counts=(36 24 60 60 18 18); job_prefix=both_on ;;
  singles) queue="${base}_singles_v1"; counts=(90 120 300 300 90 90); job_prefix=singles ;;
  *) echo 'Scope must be full, both-on, or singles.' >&2; exit 2 ;;
esac
mkdir -p "$queue"
exec 9>"$base.lock"
flock -n 9 || { echo 'Another submission is active.' >&2; exit 1; }
if [[ "$scope" == full ]]; then
  conflicts=("${base}_both_on_v1" "${base}_singles_v1")
else
  conflicts=("${base}_v1")
fi
for dir in "${conflicts[@]}"; do
  if compgen -G "$dir/*/*.id" >/dev/null; then
    echo "Overlapping submission found in $dir. Use the same workflow; use singles after both-on." >&2
    exit 1
  fi
done
aid=$(squeue -h -u "$USER" -o '%F|%j' | awk -F'|' '$2=="lp_aid_full_rgb_224_v1" {print $1}' | sort -u)
if [[ "$aid" =~ ^[0-9]+$ ]]; then
  echo "GPU work waits for AID array $aid to finish."
elif [[ -z "$aid" ]]; then
  python3 - "$project/results/aid_full_rgb_224_v1" <<'PY'
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
jobs = json.loads((root/'provenance/jobs.json').read_text())
if len(jobs) != 180 or not all(json.loads((root/j['run_id']/'complete.json').read_text())['state'] == 'complete' for j in jobs):
    sys.exit('No active AID array found and its 180 fits are not complete.')
print('All 180 AID fits are already complete.')
PY
else
  echo "More than one AID array found: $aid" >&2; exit 1
fi
submit() {
  local receipt=$1 id
  shift
  if [[ ! -s "$receipt" ]]; then
    id=$(sbatch --parsable "$@")
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]] || { echo "Unrecognized Slurm receipt: $id" >&2; exit 1; }
    printf '%s\n' "$id" > "$receipt.tmp"
    mv "$receipt.tmp" "$receipt"
  fi
  cat "$receipt"
}
worker="$PWD/slurm/jobs/component_backfill.slurm"
datasets=(outex kth uiuc dtd eurosat cifar10)
for i in "${!datasets[@]}"; do
  ds=${datasets[i]}; count=${counts[i]}
  dir="$queue/$ds"
  mkdir -p "$dir"
  common=(--chdir="$PWD" --ntasks=1 --cpus-per-task=4)
  prep=$(submit "$dir/prepare.id" "${common[@]}" --partition=cpu --mem=16G --time=02:00:00 \
    --job-name="lp_check_$ds" --output="$dir/prepare-%j.log" "$worker" prepare "$project" "$ds" --scope "$scope")
  deps="afterok:$prep"
  if [[ -n "$aid" ]]; then deps+=",afterany:$aid"; fi
  train=$(submit "$dir/train.id" "${common[@]}" --partition=gpu --gres=shard:1 --mem=32G --time=08:00:00 \
    --job-name="lp_${job_prefix}_$ds" --array="0-$((count-1))" --dependency="$deps" --kill-on-invalid-dep=yes \
    --output="$dir/%A_%a.out" --error="$dir/%A_%a.err" "$worker" run "$project" "$ds" --scope "$scope")
  printf '%-8s %3d fits  prep=%s  training=%s  %s\n' "$ds" "$count" "$prep" "$train" "$deps"
done

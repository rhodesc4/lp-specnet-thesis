#!/usr/bin/env bash
# Run from Athena. Each prepared study has its own immutable run and result directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
action=${1:-}
if [[ "$action" == download-aid ]]; then
  mkdir -p data/AID
  target=data/AID/AID.zip
  sha=79345ef1766e85f7b92cf556c809c4f32ff24228ae71aadf96780f74f48c26a4
  if [[ ! -f "$target" ]]; then
    curl -fL --retry 4 --connect-timeout 30 -C - \
      'https://huggingface.co/datasets/isaaccorley/aid/resolve/e6767964e40f567a18eac6e6ca5fce397e4ce411/AID.zip?download=true' \
      -o "$target.part"
    printf '%s  %s\n' "$sha" "$target.part" | sha256sum -c -
    mv "$target.part" "$target"
  fi
  printf '%s  %s\n' "$sha" "$target" | sha256sum -c -
  exit
fi
case "$action" in
  prepare|dry-run|submit) ;;
  *) echo 'Usage: bash slurm/full_image_matrix.sh download-aid | {prepare,dry-run,submit} [ucmerced|1200tex|aid]' >&2; exit 2 ;;
esac
datasets=(ucmerced 1200tex aid)
if [[ $# -eq 2 ]]; then datasets=("$2"); elif [[ $# -ne 1 ]]; then exit 2; fi
if [[ "$action" == prepare ]] || ! command -v python >/dev/null; then
  set +u
  module load miniconda3
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate texture_cnn
  set -u
  export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
  export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
fi
for dataset in "${datasets[@]}"; do
  case "$dataset" in
    ucmerced) dir=UCMerced; archive=UCMerced_LandUse.zip; size=224; mem=16G
      sha=06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb ;;
    1200tex) dir=1200Tex; archive=1200Tex.tar; size=128; mem=12G
      sha=09a4abc3e976fbd66b929da73291b133b778a0441843475e5a20727792ffa2a8 ;;
    aid) dir=AID; archive=AID.zip; size=224; mem=24G
      sha=79345ef1766e85f7b92cf556c809c4f32ff24228ae71aadf96780f74f48c26a4 ;;
    *) echo "Unrecognized dataset: $dataset" >&2; exit 2 ;;
  esac
  parent="$PWD/data/$dir"
  root="$parent/full_matrix_source_v1"
  study="${dataset}_full_rgb_${size}_v1"
  if [[ "$action" == prepare ]]; then
    printf '%s  %s\n' "$sha" "$parent/$archive" | sha256sum -c -
    if [[ ! -d "$root" ]]; then
      stage=$(mktemp -d "$parent/.full-matrix-XXXXXXXX")
      if [[ "$archive" == *.zip ]]; then unzip -q "$parent/$archive" -d "$stage"
      else tar -xf "$parent/$archive" -C "$stage"; fi
      mv -T "$stage" "$root"
    fi
    python -m lpspecnet.native_representations prepare --study "$study" \
      --data-root "$root" --config "configs/native_${dataset}_${size}.json"
  else
    args=()
    if [[ "$action" == dry-run ]]; then args+=(--dry-run); fi
    LP_GRES=shard:1 LP_CPUS=4 LP_MEM="$mem" LP_MAX_PARALLEL="${LP_MAX_PARALLEL:-180}" \
      bash slurm/submit_matched.sh "$study" "$root" "${args[@]}"
  fi
done

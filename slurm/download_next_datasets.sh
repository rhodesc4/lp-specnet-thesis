#!/usr/bin/env bash
# Download archives only. Dataset/split verification precedes future training setup.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
fetch() {
  local directory=$1 filename=$2 url=$3 expected=$4
  mkdir -p "data/$directory"
  local target="data/$directory/$filename"
  if [[ ! -f "$target" ]]; then
    curl --fail --location --retry 4 --connect-timeout 30 --continue-at - "$url" -o "$target.part"
    if [[ -n "$expected" ]]; then
      printf '%s  %s\n' "$expected" "$target.part" | sha256sum --check -
    elif [[ "$filename" == *.zip ]]; then
      unzip -tq "$target.part"
    else
      tar -tf "$target.part" >/dev/null
    fi
    mv "$target.part" "$target"
  fi
  if [[ -n "$expected" ]]; then
    printf '%s  %s\n' "$expected" "$target" | sha256sum --check -
  elif [[ "$filename" == *.zip ]]; then
    unzip -tq "$target"
  else
    tar -tf "$target" >/dev/null
  fi
  sha256sum "$target" > "$target.sha256"
  printf '%s\n' "$url" > "$target.source-url.txt"
  du -h "$target"
}
fetch UCMerced UCMerced_LandUse.zip \
  'https://hf.co/datasets/torchgeo/ucmerced/resolve/7c5ef3454d9b1cccfa7ccde0c01fc8f00a45909a/UCMerced_LandUse.zip' \
  '06c539ef28703a58fb07bd2837991ac7c48b813b00bb12ac197efd813a18daeb'
fetch RESISC45 NWPU-RESISC45.zip \
  'https://hf.co/datasets/isaaccorley/resisc45/resolve/883edc0eee77b2c84225472f10f126e3ed83fa6e/NWPU-RESISC45.zip' \
  'beeecd0b63656290ae6d65cf7763185b0c1c4c54a753ef8088d6fba3faaf1f53'
fetch FMD FMD.zip 'https://people.csail.mit.edu/celiu/CVPR2010/FMD/FMD.zip' ''
fetch 1200Tex 1200Tex.tar 'https://scg.ifsc.usp.br/dataset/1200Tex.tar' ''

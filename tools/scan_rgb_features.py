"""Scan DTD RGB statistics for non-finite or extreme values.

Usage:
    python tools/scan_rgb_features.py --data_root /path/to/dtd
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from lpspecnet.data.dtd import load_dtd_split_with_val
from lpspecnet.data.uiuc import load_rgb_square
from lpspecnet.features import spectral_stats as ef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--img_size", type=int, default=200)
    ap.add_argument("--use_fixed_extractor", action="store_true",
                    help="Use the patched extractors (expect: zero offenders)")
    args = ap.parse_args()

    if args.use_fixed_extractor:
        extract = lambda arr: ef.extract_all_features_rgb(arr)
    else:
        # Retained for compatibility with earlier command lines.
        def extract(arr):
            feats = ef.extract_all_features_rgb(arr)
            return feats

    # Record the partition of each image in every split.
    partition_of = defaultdict(dict)  # {str(path): {split: "train"|"val"|"test"}}
    pool = {}
    for s in range(1, 11):
        _, tr, va, te = load_dtd_split_with_val(args.data_root, s)
        for p, l in tr:
            pool[str(p)] = p; partition_of[str(p)][s] = "train"
        for p, l in va:
            pool[str(p)] = p; partition_of[str(p)][s] = "val"
        for p, l in te:
            pool[str(p)] = p; partition_of[str(p)][s] = "test"
    print(f"Scanning {len(pool)} images...")

    offenders, worst = [], (0.0, None)
    for i, (key, path) in enumerate(sorted(pool.items())):
        arr = load_rgb_square(path, args.img_size)
        feats = extract(arr)
        if not np.isfinite(feats).all():
            n_bad = int((~np.isfinite(feats)).sum())
            offenders.append((key, n_bad))
        m = float(np.abs(np.nan_to_num(feats)).max())
        if m > worst[0]:
            worst = (m, key)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(pool)}...")

    print(f"\nNon-finite feature vectors: {len(offenders)}")
    collapsed = {1, 2, 9, 10}
    for key, n_bad in offenders:
        parts = partition_of[key]
        train_splits = sorted(s for s, p in parts.items() if p == "train")
        hit = sorted(set(train_splits) & collapsed)
        print(f"  {key}  ({n_bad} non-finite)  train in splits {train_splits}"
              f"  --> poisons collapsed splits {hit if hit else 'NONE'}")
    print(f"\nMax |feature| overall: {worst[0]:.3e}  ({worst[1]})")

    if offenders:
        all_poisoned = set()
        for key, _ in offenders:
            all_poisoned |= {s for s, p in partition_of[key].items() if p == "train"}
        print(f"\nSplits with >=1 offender in TRAIN: {sorted(all_poisoned)}")
        print(f"Collapsed in your runs:              {sorted(collapsed)}")
        print("MATCH!" if all_poisoned == collapsed else
              "pattern differs — check val/test placement too")


if __name__ == "__main__":
    main()

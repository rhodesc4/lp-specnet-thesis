#!/usr/bin/env python3
"""Create a three-row diagram from Outex's physical rotation acquisitions.

    rows: Texture | Cartesian log(1+|F|) | Log-Polar log(1+|F|)
    cols: 0, 5, 10, 15, 30, 45, 60, 75, 90 degrees

Usage:
    python figures/make_outex_rotation_diagram.py --data_root /path/to/Outex
    python figures/make_outex_rotation_diagram.py --data_root /path/to/Outex \
        --class_name granite --sample_index 3 \
        --out outex_rotations.png --dpi 300
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from lpspecnet.data.outex import _locate, parse_classes, parse_split, parse_defs
from lpspecnet.features.logpolar import cartesian_fft, logpolar_fft

ANGLES = [0, 5, 10, 15, 30, 45, 60, 75, 90]


def build_class_angle_index(root: Path):
    """{classID: {angle: [filenames sorted]}} from train.txt + test.txt + defs.txt.

    The i-th file at each angle within a class is the same physical sample
    (Outex images each of its 20 samples/class under all 9 rotations).
    """
    classes_path = _locate(root, "classes.txt")
    train_raw = parse_split(_locate(root, "train.txt"))
    test_raw = parse_split(_locate(root, "test.txt"))
    angle_map = parse_defs(_locate(root, "defs.txt"))
    class_names = parse_classes(classes_path)

    idx = {}
    for fn, lbl in train_raw + test_raw:
        a = angle_map.get(fn)
        if a in ANGLES:
            idx.setdefault(lbl, {}).setdefault(a, []).append(fn)
    for lbl in idx:
        for a in idx[lbl]:
            idx[lbl][a].sort()
    return class_names, idx


def main():
    ap = argparse.ArgumentParser(description="Outex physical rotations: 3 rows x 9 angles")
    ap.add_argument("--data_root", default="./Outex-TC-00010")
    ap.add_argument("--class_name", default=None,
                    help="texture class name (default: first class in classes.txt)")
    ap.add_argument("--sample_index", type=int, default=0,
                    help="which physical sample within the class (0-19)")
    ap.add_argument("--file", default=None,
                    help="exact image filename (e.g. 002700.bmp); locates its "
                         "class + sample index automatically, overriding "
                         "--class_name/--sample_index")
    ap.add_argument("--fft_size", type=int, default=200)
    ap.add_argument("--cmap", default="gray")
    ap.add_argument("--out", default="outex_rotation_diagram.png")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    root = Path(args.data_root)
    images_dir = root / "images"
    class_names, idx = build_class_angle_index(root)

    if args.file is not None:
        stem = Path(args.file).stem
        hit = None
        for lbl_c, angles_d in idx.items():
            for a, fns in angles_d.items():
                stems = [Path(f).stem for f in fns]
                if stem in stems:
                    hit = (lbl_c, a, stems.index(stem))
                    break
            if hit:
                break
        if hit is None:
            raise SystemExit(f"file '{args.file}' not found in train/test splits")
        lbl, a0, args.sample_index = hit
        print(f"--file {args.file} -> class '{class_names[lbl]}', "
              f"angle {a0} deg, sample_index {args.sample_index}")
    elif args.class_name is None:
        lbl = 0
    else:
        matches = [i for i, n in enumerate(class_names) if n and args.class_name.lower() in n.lower()]
        if not matches:
            raise SystemExit(f"class '{args.class_name}' not found; options: "
                             f"{[n for n in class_names if n]}")
        lbl = matches[0]

    per_angle = idx.get(lbl, {})
    missing = [a for a in ANGLES if not per_angle.get(a)]
    if missing:
        raise SystemExit(f"class {class_names[lbl]}: no files for angles {missing}")
    n_samples = min(len(per_angle[a]) for a in ANGLES)
    if args.sample_index >= n_samples:
        raise SystemExit(f"--sample_index {args.sample_index} out of range "
                         f"(class {class_names[lbl]} has {n_samples} samples/angle)")

    files = [per_angle[a][args.sample_index] for a in ANGLES]
    print(f"class: {class_names[lbl]} | sample #{args.sample_index}")
    for a, fn in zip(ANGLES, files):
        print(f"  {a:>3} deg : {fn}")

    # Keep rotated labels short enough to fit within each row.
    row_labels = ["Texture", "Cartesian FFT", "Log-Polar FFT"]
    FS_DEG, FS_ROW = 26, 16          # degree headers / row labels
    fig, axes = plt.subplots(3, 9, figsize=(20, 6.4), facecolor="white")
    fig.subplots_adjust(left=0.04, right=0.998, top=0.88, bottom=0.015,
                        wspace=0.04, hspace=0.05)

    for j, (a, fn) in enumerate(zip(ANGLES, files)):
        img = np.asarray(Image.open(images_dir / fn).convert("L"), dtype=np.float32)
        cart = cartesian_fft(img, output_size=args.fft_size)
        lp = logpolar_fft(img, angular_bins=args.fft_size, radial_bins=args.fft_size)
        for i, arr in enumerate((img / 255.0 if img.max() > 1 else img, cart, lp)):
            ax = axes[i, j]
            ax.imshow(arr, cmap=args.cmap, vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[0, j].set_title(f"{a}\u00b0", fontsize=FS_DEG, fontweight="bold",
                             color="#2e2a24", pad=8)

    for i, lab in enumerate(row_labels):
        # Place labels manually for consistent rotated alignment.
        axes[i, 0].text(-0.10, 0.5, lab, transform=axes[i, 0].transAxes,
                        fontsize=FS_ROW, fontweight="bold", color="#2e2a24",
                        rotation=90, ha="center", va="center")

    out_path = Path(args.out)
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    other = out_path.with_suffix(".png" if out_path.suffix.lower() == ".pdf" else ".pdf")
    fig.savefig(other, dpi=args.dpi, bbox_inches="tight", pad_inches=0.05,
                facecolor="white")
    print(f"Saved rotation diagram: {out_path}")
    print(f"Saved rotation diagram: {other}")


if __name__ == "__main__":
    main()

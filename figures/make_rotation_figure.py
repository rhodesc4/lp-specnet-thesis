"""Plot an image and its spectra across a rotation sweep.

Layout (rows x columns), one column per angle:

              0deg   30deg   45deg   60deg   90deg
    Texture   ...    ...     ...     ...     ...
    Cartesian ...    ...     ...     ...     ...
    Log-Polar ...    ...     ...     ...     ...

Usage:
    python figures/make_rotation_figure.py texture.png
    python figures/make_rotation_figure.py texture.png --angles 0 30 60 90
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from lpspecnet.features.logpolar import cartesian_fft, logpolar_fft

plt.rcParams.update({
    "figure.facecolor": "white",
    "font.size": 10,
    "savefig.bbox": "tight",
})


def load_gray(path):
    return np.array(ImageOps.grayscale(Image.open(path)), dtype=np.float32)


def center_crop(arr, size):
    h, w = arr.shape
    return arr[(h - size) // 2:(h - size) // 2 + size,
              (w - size) // 2:(w - size) // 2 + size]


def prepare(path, angle, size):
    """Artifact-free rotation: rotate the full square, crop the inscribed square."""
    src = load_gray(path)
    s = min(src.shape)
    src = center_crop(src, s)
    M = cv2.getRotationMatrix2D((s / 2, s / 2), angle, 1.0)
    rot = cv2.warpAffine(src, M, (s, s), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
    ins = int(s / np.sqrt(2))
    rot = center_crop(rot, ins)
    return cv2.resize(rot, (size, size), interpolation=cv2.INTER_LINEAR)


def make_figure(path, angles, size, out, dpi, cmap):
    ncol = len(angles)
    # Compact, full-width layout
    fig, axes = plt.subplots(3, ncol, figsize=(7.1, 3.35))
    axes = np.atleast_2d(axes)

    row_labels = ["Texture", "Cartesian\n" + r"$\log(1{+}|F|)$", "Log-Polar\n" + r"$\log(1{+}|F|)$"]

    for j, angle in enumerate(angles):
        img = prepare(path, angle, size)
        panels = [
            img,
            cartesian_fft(img, output_size=size),
            logpolar_fft(img, angular_bins=size, radial_bins=size),
        ]
        for i, (ax, panel) in enumerate(zip(axes[:, j], panels)):
            ax.imshow(panel, cmap=cmap, aspect="equal")
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(f"{angle:g}\u00b0", fontsize=10, fontweight="bold", pad=3)
            if j == 0:
                ax.set_ylabel(row_labels[i], fontsize=8, labelpad=3)

    fig.subplots_adjust(hspace=0.05, wspace=0.05, top=0.94, bottom=0.02, left=0.14, right=0.995)

    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    print(f"wrote {out}  ({ncol} angles: {', '.join(f'{a:g}' for a in angles)})")


def main():
    ap = argparse.ArgumentParser(description="Multi-angle log-polar rotation-shift figure")
    ap.add_argument("image", help="Input texture image (use an oriented texture)")
    ap.add_argument("--angles", type=float, nargs="+", default=[0, 30, 45, 60, 90],
                    help="Rotation angles in degrees (default: 0 30 45 60 90)")
    ap.add_argument("--size", type=int, default=200)
    ap.add_argument("--out", default="fig_rotation.pdf")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--cmap", default="gray")
    args = ap.parse_args()

    if not Path(args.image).exists():
        raise SystemExit(f"not found: {args.image}")
    make_figure(args.image, args.angles, args.size, args.out, args.dpi, args.cmap)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export borderless input, FFT, and log-polar panels for the model diagram.

Filenames match the TikZ prompt placeholders exactly:
    placeholder_input.png      - the input texture (grayscale)
    placeholder_fft.png        - cartesian FFT magnitude (log-scaled)
    placeholder_logpolar.png   - log-polar spectrum (model input)

Usage:
    python figures/make_diagram_images.py --image /path/to/texture.png
    python figures/make_diagram_images.py --image texture.bmp --out_dir diagram_imgs

Pick a visually distinctive texture (clear directional structure reads best in
the log-polar panel). Output images are square, borderless, axes-free — drop
straight into \\includegraphics.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lpspecnet.data.uiuc import load_gray_square
from lpspecnet.features.logpolar import cartesian_fft, logpolar_fft


def save_clean(arr, path: Path, dpi: int, cmap: str = "gray"):
    """Save an array as a borderless square PNG (no axes, no padding)."""
    fig = plt.figure(figsize=(3, 3), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(arr, cmap=cmap, vmin=0, vmax=1 if arr.max() <= 1 else None,
              interpolation="nearest")
    ax.axis("off")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="path to a texture image")
    ap.add_argument("--out_dir", default=".", help="where to write the PNGs")
    ap.add_argument("--img_size", type=int, default=512,
                    help="center-crop resize for the input panel")
    ap.add_argument("--fft_size", type=int, default=200,
                    help="spectrum size (model input resolution)")
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--cmap", default="gray")
    args = ap.parse_args()

    img = load_gray_square(args.image, args.img_size)
    spec_cart = cartesian_fft(img, output_size=args.fft_size)
    spec_lp = logpolar_fft(img, angular_bins=args.fft_size, radial_bins=args.fft_size)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_clean(img, out / "placeholder_input.png", args.dpi, args.cmap)
    save_clean(spec_cart, out / "placeholder_fft.png", args.dpi, args.cmap)
    save_clean(spec_lp, out / "placeholder_logpolar.png", args.dpi, args.cmap)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create the paper's input-to-classification pipeline diagram.

Usage:
    python figures/make_hero_diagram.py --image /path/to/texture.bmp
    python figures/make_hero_diagram.py --image /path/to/texture.bmp \
        --out hero.png --dpi 300
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from lpspecnet.data.uiuc import load_gray_square
from lpspecnet.features.logpolar import cartesian_fft, logpolar_fft


def add_underbrace(ax, x0, x1, y, label, depth=0.28, spike=0.3, color="#5a544a"):
    """Draw a curly underbrace (x0..x1 at top y, spike pointing down) + label."""
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    xm, d = (x0 + x1) / 2, 0.35
    verts = [(x0, y - depth),
             (x0, y), (x0 + d, y), (xm - d, y),          # left cap curl + arm
             (xm, y), (xm, y + depth + spike),           # spike down
             (xm, y), (xm + d, y),                       # spike back up
             (x1 - d, y),                                # right arm
             (x1, y), (x1, y - depth)]                   # right cap curl
    codes = [Path.MOVETO,
             Path.CURVE3, Path.CURVE3, Path.LINETO,
             Path.CURVE3, Path.CURVE3,
             Path.CURVE3, Path.CURVE3,
             Path.LINETO,
             Path.CURVE3, Path.CURVE3]
    ax.add_patch(PathPatch(Path(verts, codes), fill=False, lw=1.4, ec=color,
                           capstyle="round"))
    ax.text(xm, y - depth - spike - 0.35, label, ha="center", va="top",
            fontsize=10.5, color=color)


def draw_cnn_stage(ax):
    """Conv-stack schematic: blocks (braced) -> GAP -> FC -> class-score bars."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    # Convolutional stages
    blocks = [(0.3, 2.9, 1.5, 4.2), (2.1, 3.3, 1.2, 3.4), (3.6, 3.7, 0.95, 2.6)]
    for (x, y, w, h) in blocks:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                    fc="#e8e2d8", ec="#5a544a", lw=1.2))
    # Stage label
    add_underbrace(ax, 0.35, 4.5, 2.0, label="conv blocks")
    # Classification head
    ax.add_patch(FancyBboxPatch((5.3, 3.9), 1.1, 2.2, boxstyle="round,pad=0.05",
                                fc="#dde4d8", ec="#4a5a44", lw=1.2))
    ax.text(5.85, 5.0, "GAP", ha="center", va="center", fontsize=9.5, color="#3a4a34")
    ax.add_patch(FancyBboxPatch((7.0, 4.2), 1.0, 1.6, boxstyle="round,pad=0.05",
                                fc="#d8dfe4", ec="#44505a", lw=1.2))
    ax.text(7.5, 5.0, "FC", ha="center", va="center", fontsize=9.5, color="#34404a")
    # Class scores
    heights = [0.5, 0.85, 0.4, 2.2, 0.65, 0.45]
    base, bw = 3.9, 0.17
    for k, h in enumerate(heights):
        top = h == max(heights)
        ax.add_patch(plt.Rectangle((8.55 + k * 0.24, base), bw, h,
                                   fc="#b06a4a" if top else "#8f8a80",
                                   ec="none"))
    # Connections
    for x0, x1 in [(1.8, 2.1), (3.3, 3.6), (4.55, 5.3), (6.4, 7.0), (8.0, 8.45)]:
        ax.annotate("", xy=(x1, 5.0), xytext=(x0, 5.0),
                    arrowprops=dict(arrowstyle="-|>", color="#5a544a", lw=1.4))


def main():
    ap = argparse.ArgumentParser(description="Hero diagram: texture -> FFT -> log-polar -> CNN")
    ap.add_argument("--image", required=True, help="path to any texture image (bmp/jpg/png)")
    ap.add_argument("--out", default="hero_diagram.png")
    ap.add_argument("--img_size", type=int, default=512, help="center-crop resize (project default)")
    ap.add_argument("--fft_size", type=int, default=200, help="spectrum panel size (model input)")
    ap.add_argument("--cmap", default="gray")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    img = load_gray_square(args.image, args.img_size)
    spec_cart = cartesian_fft(img, output_size=args.fft_size)
    spec_lp = logpolar_fft(img, angular_bins=args.fft_size, radial_bins=args.fft_size)

    fig = plt.figure(figsize=(15.5, 4.0), facecolor="white")
    fig.subplots_adjust(left=0.015, right=0.99, top=0.82, bottom=0.03, wspace=0.14)

    stages = [
        (img, "1 · Input texture"),
        (spec_cart, "2 · FFT magnitude (log)"),
        (spec_lp, "3 · Log-polar spectrum"),
    ]
    axes = []
    for i, (arr, title) in enumerate(stages):
        ax = fig.add_subplot(1, 4, i + 1)
        ax.imshow(arr, cmap=args.cmap, vmin=0, vmax=1 if arr.max() <= 1 else None)
        ax.set_title(title, fontsize=14, fontweight="bold", color="#2e2a24", pad=8)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        axes.append(ax)

    # Log-polar axes
    lp = axes[2]
    lp.set_xlabel(r"log radius $\rightarrow$", fontsize=9.5, color="#5a544a")
    lp.text(0.03, 0.03, r"$\theta$ $\downarrow$", transform=lp.transAxes,
            fontsize=10, color="#2e2a24", va="bottom", ha="left",
            bbox=dict(fc="white", ec="none", alpha=0.65, pad=1.5))

    ax_cnn = fig.add_subplot(1, 4, 4)
    ax_cnn.set_title("4 · CNN classifier", fontsize=14, fontweight="bold", color="#2e2a24", pad=8)
    draw_cnn_stage(ax_cnn)
    axes.append(ax_cnn)

    # Arrows between panels
    overlay = fig.add_axes([0, 0, 1, 1]); overlay.axis("off"); overlay.set_xlim(0, 1); overlay.set_ylim(0, 1)
    for i in range(3):
        b0, b1 = axes[i].get_position(), axes[i + 1].get_position()
        x0, x1 = b0.x1 + 0.006, b1.x0 - 0.006
        y = (b0.y0 + b0.y1) / 2
        overlay.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                          mutation_scale=22, lw=2.0, color="#5a544a"))

    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight", pad_inches=0.06,
                facecolor="white")
    print(f"Saved hero diagram: {args.out}")


if __name__ == "__main__":
    main()

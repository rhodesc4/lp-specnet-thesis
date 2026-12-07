"""Save a log-polar or Cartesian spectrum using the model's preprocessing.

Usage:
    python figures/save_logpolar.py texture.png
    python figures/save_logpolar.py texture.png --mode cartesian
    python figures/save_logpolar.py texture.png --rotate 90 --labeled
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


def load_gray_square(path, size, rotate=0.0):
    """Grayscale -> square -> (optional artifact-free rotation) -> resize."""
    arr = np.array(ImageOps.grayscale(Image.open(path)), dtype=np.float32)
    h, w = arr.shape
    s = min(h, w)
    arr = arr[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]

    if rotate:
        # Crop the inscribed square after rotation to avoid border artifacts.
        M = cv2.getRotationMatrix2D((s / 2, s / 2), rotate, 1.0)
        arr = cv2.warpAffine(arr, M, (s, s), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REFLECT)
        ins = int(s / np.sqrt(2))
        arr = arr[(s - ins) // 2:(s - ins) // 2 + ins,
                  (s - ins) // 2:(s - ins) // 2 + ins]

    return cv2.resize(arr, (size, size), interpolation=cv2.INTER_LINEAR)


def main():
    ap = argparse.ArgumentParser(description="Save an image's log-polar magnitude spectrum")
    ap.add_argument("image", help="Input image")
    ap.add_argument("--out", default=None, help="Output file (default: <image>_logpolar.png)")
    ap.add_argument("--mode", choices=["logpolar", "cartesian"], default="logpolar")
    ap.add_argument("--size", type=int, default=200, help="Spectrum size (default 200)")
    ap.add_argument("--rotate", type=float, default=0.0,
                    help="Rotate the image first, by this many degrees")
    ap.add_argument("--cmap", default="gray", help="'gray', 'viridis', 'inferno', ...")
    ap.add_argument("--labeled", action="store_true",
                    help="Save with axis labels/colorbar instead of a raw image")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    src = Path(args.image)
    if not src.exists():
        raise SystemExit(f"not found: {src}")

    img = load_gray_square(src, args.size, args.rotate)

    if args.mode == "logpolar":
        spec = logpolar_fft(img, angular_bins=args.size, radial_bins=args.size)
    else:
        spec = cartesian_fft(img, output_size=args.size)

    out = Path(args.out) if args.out else src.with_name(f"{src.stem}_{args.mode}.png")

    if args.labeled:
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        im = ax.imshow(spec, cmap=args.cmap, aspect="equal")
        if args.mode == "logpolar":
            ax.set_xlabel(r"$\log r$  (spatial frequency)")
            ax.set_ylabel(r"$\theta$  (orientation)")
        else:
            ax.set_xlabel("$u$")
            ax.set_ylabel("$v$")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, label=r"$\log(1+|F|)$, normalized")
        fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        # Save one image pixel per spectrum bin.
        plt.imsave(out, spec, cmap=args.cmap, vmin=0, vmax=1)

    print(f"wrote {out}   ({args.mode}, {spec.shape[0]}x{spec.shape[1]}, "
          f"range [{spec.min():.3f}, {spec.max():.3f}])")


if __name__ == "__main__":
    main()

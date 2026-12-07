"""Visualize Cartesian and log-polar FFT spectra.

Usage:
    python tools/main.py --mode cartesian
    python tools/main.py --mode logpolar
    python tools/main.py --mode compare
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps


def process_image(path, size=256):
    image = Image.open(path)
    processed = image.resize((size, size))
    processed = ImageOps.grayscale(processed)
    return processed


def fft_image(img):
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-10)
    return magnitude_spectrum, fshift


def compute_logpolar_spectrum(fshift, angular_bins=256, radial_bins=256):
    """Convert a Cartesian FFT magnitude spectrum to log-polar coordinates."""
    mag = np.abs(fshift)
    mag_log = np.log1p(mag)

    H, W = mag_log.shape
    center = (W // 2, H // 2)
    max_radius = min(H, W) // 2

    mag_logpolar = cv2.warpPolar(
        mag_log.astype(np.float32),
        dsize=(radial_bins, angular_bins),
        center=center,
        maxRadius=max_radius,
        flags=cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR,
    )
    return mag_logpolar


def compute_region_energies(fshift):
    h, w = fshift.shape
    cy, cx = h // 2, w // 2

    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    energy_density = np.abs(fshift) ** 2
    energy_density[cy, cx] = 0

    low_bound = 15
    mid_bound = 60

    low_mask = dist <= low_bound
    mid_mask = (dist > low_bound) & (dist <= mid_bound)
    high_mask = dist > mid_bound

    low_energy = np.sum(energy_density[low_mask])
    mid_energy = np.sum(energy_density[mid_mask])
    high_energy = np.sum(energy_density[high_mask])

    return low_energy, mid_energy, high_energy


def plot_energies(energies, file_names, output_dir):
    energies_np = np.array(energies)
    totals = energies_np.sum(axis=1, keepdims=True)
    percentages = (energies_np / totals) * 100

    lows = percentages[:, 0]
    mids = percentages[:, 1]
    highs = percentages[:, 2]

    plt.figure(figsize=(10, 6))
    plt.bar(file_names, lows, label="Low (Smooth)", color="#456990")
    plt.bar(file_names, mids, bottom=lows, label="Mid (Patterns)", color="#ef767a")
    plt.bar(
        file_names, highs, bottom=lows + mids, label="High (Detail)", color="#fca311"
    )

    plt.ylabel("Percentage of Total Energy (%)")
    plt.title("Texture Analysis: Frequency Energy Distribution")
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "energies.png", dpi=300)
    plt.show()


def plot_spectrum_masks(
    image_np, magnitude_spectrum, file_name, output_dir, low_bound=15, mid_bound=60
):
    plt.figure(figsize=(10, 5))

    plt.subplot(121)
    plt.imshow(image_np, cmap="magma")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(122)
    plt.imshow(magnitude_spectrum, cmap="magma")

    h, w = magnitude_spectrum.shape
    cx, cy = w // 2, h // 2

    circ_low = plt.Circle(
        (cx, cy),
        low_bound,
        color="cyan",
        fill=False,
        linewidth=2,
        label="Low-Mid Boundary",
    )
    circ_mid = plt.Circle(
        (cx, cy),
        mid_bound,
        color="lime",
        fill=False,
        linewidth=2,
        label="Mid-High Boundary",
    )

    ax = plt.gca()
    ax.add_patch(circ_low)
    ax.add_patch(circ_mid)

    plt.title("Magnitude Spectrum w/ FFT Regions Overlay")
    plt.legend()
    plt.suptitle(file_name)
    plt.savefig(output_dir / f"{file_name}_spectrum.png", dpi=300)
    plt.show()


def plot_logpolar(image_np, logpolar_spectrum, file_name, output_dir):
    """Plot original image alongside its log-polar FFT spectrum."""
    plt.figure(figsize=(10, 5))

    plt.subplot(121)
    plt.imshow(image_np, cmap="magma")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(122)
    plt.imshow(logpolar_spectrum, cmap="magma", aspect="auto")
    plt.xlabel("Log(Radius) →  frequency distance from center")
    plt.ylabel("Angle (θ) →  orientation")
    plt.title("Log-Polar FFT Spectrum")

    plt.suptitle(file_name)
    plt.tight_layout()
    plt.savefig(output_dir / f"{file_name}_logpolar.png", dpi=300)
    plt.show()


def plot_comparison(
    image_np, magnitude_spectrum, logpolar_spectrum, file_name, output_dir
):
    """Side-by-side: Original | Cartesian FFT | Log-Polar FFT."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image_np, cmap="magma")
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(magnitude_spectrum, cmap="magma")
    axes[1].set_title("Cartesian FFT")
    axes[1].axis("off")

    axes[2].imshow(logpolar_spectrum, cmap="magma", aspect="auto")
    axes[2].set_title("Log-Polar FFT")
    axes[2].set_xlabel("Log(Radius)")
    axes[2].set_ylabel("Angle (θ)")

    plt.suptitle(file_name, fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / f"{file_name}_compare.png", dpi=300)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Texture FFT Visualization")
    parser.add_argument(
        "--mode",
        type=str,
        default="compare",
        choices=["cartesian", "logpolar", "compare"],
        help="cartesian = original spectra, logpolar = log-polar only, compare = all three side-by-side",
    )
    parser.add_argument(
        "--no-show", action="store_true", help="Save plots without displaying"
    )
    args = parser.parse_args()

    if args.no_show:
        import matplotlib

        matplotlib.use("Agg")

    path_variable = Path("./textures")
    output_dir = Path("./textures_processed")
    plot_dir = Path("./plots")
    output_dir.mkdir(exist_ok=True)
    plot_dir.mkdir(exist_ok=True)

    # Process each texture in the input directory.
    for file in path_variable.glob("*.png"):
        processed_img = process_image(file)
        save_path = output_dir / file.name
        processed_img.save(save_path)
        print(f"Saved: {save_path}")

    file_names = []
    energies = []

    for file in sorted(output_dir.glob("*.png")):
        with Image.open(file) as img:
            image_np = np.array(img)

        magnitude_spectrum, fshift = fft_image(image_np)
        file_name = Path(file).stem
        file_names.append(file_name)

        energies.append(compute_region_energies(fshift))

        if args.mode == "cartesian":
            plot_spectrum_masks(image_np, magnitude_spectrum, file_name, plot_dir)

        elif args.mode == "logpolar":
            logpolar = compute_logpolar_spectrum(fshift)
            plot_logpolar(image_np, logpolar, file_name, plot_dir)

        elif args.mode == "compare":
            logpolar = compute_logpolar_spectrum(fshift)
            plot_comparison(image_np, magnitude_spectrum, logpolar, file_name, plot_dir)

    plot_energies(energies, file_names, plot_dir)


if __name__ == "__main__":
    main()

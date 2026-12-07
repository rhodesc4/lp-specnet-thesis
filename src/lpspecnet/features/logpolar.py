"""Cartesian and log-polar FFT preprocessing for grayscale and RGB images."""

import cv2
import numpy as np
from numpy.fft import fft2, fftshift


def compute_fft_magnitude(img: np.ndarray, window: bool = False) -> np.ndarray:
    """Compute centered FFT magnitude spectrum with log compression.

    Args:
        img: Single-channel image (H, W), uint8 or float.
        window: Subtract the mean and apply a 2D Hann window before the FFT.

    Returns:
        Log-compressed magnitude spectrum, same spatial size as input.
    """
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
    elif img.max() > 1.0:
        img = img.astype(np.float32) / 255.0

    if window:
        img = img - img.mean()
        win = np.outer(np.hanning(img.shape[0]), np.hanning(img.shape[1]))
        img = img * win.astype(np.float32)

    f = fft2(img)
    f_shifted = fftshift(f)
    mag = np.abs(f_shifted)
    mag = np.log1p(mag)
    return mag


def _normalize(arr: np.ndarray) -> np.ndarray:
    """Normalize array to [0, 1]."""
    mn, mx = arr.min(), arr.max()
    if mx - mn > 1e-10:
        return ((arr - mn) / (mx - mn)).astype(np.float32)
    return np.zeros_like(arr, dtype=np.float32)


def cartesian_fft(
    img: np.ndarray, output_size: int = 200, window: bool = False,
    rgb_global_norm: bool = False,
) -> np.ndarray:
    """Compute Cartesian FFT spectrum, resized and normalized for CNN input.

    Args:
        img: Grayscale (H, W) or RGB (H, W, 3) image.
        output_size: Resize spectrum to (output_size, output_size).
        window: Hann-window + mean-removal before the FFT (see compute_fft_magnitude).
        rgb_global_norm: Normalize RGB spectra with one shared min/max.

    Returns:
        Grayscale: (output_size, output_size)
        RGB: (3, output_size, output_size) — channels-first for PyTorch
    """
    if img.ndim == 3 and img.shape[2] == 3:
        channels = []
        for c in range(3):
            mag = compute_fft_magnitude(img[:, :, c], window=window)
            mag = cv2.resize(
                mag, (output_size, output_size), interpolation=cv2.INTER_LINEAR
            )
            channels.append(mag if rgb_global_norm else _normalize(mag))
        stacked = np.stack(channels, axis=0)  # (3, H, W)
        return _normalize(stacked) if rgb_global_norm else stacked
    else:
        mag = compute_fft_magnitude(img, window=window)
        mag = cv2.resize(
            mag, (output_size, output_size), interpolation=cv2.INTER_LINEAR
        )
        return _normalize(mag)


def logpolar_fft(
    img: np.ndarray, angular_bins: int = 200, radial_bins: int = 200, window: bool = False,
    rgb_global_norm: bool = False,
) -> np.ndarray:
    """Compute Log-Polar FFT spectrum for rotation/scale invariance.

    Args:
        img: Grayscale (H, W) or RGB (H, W, 3) image.
        angular_bins: Number of angular samples.
        radial_bins: Number of radial samples.
        window: Hann-window + mean-removal before the FFT (see compute_fft_magnitude).
        rgb_global_norm: Normalize RGB spectra with one shared min/max.

    Returns:
        Grayscale: (angular_bins, radial_bins) — rows = theta, cols = log-radius
        RGB: (3, angular_bins, radial_bins) — channels-first for PyTorch
    """

    def _single_channel_logpolar(single_ch, normalize=True):
        mag = compute_fft_magnitude(single_ch, window=window)
        H, W = mag.shape
        center = (W // 2, H // 2)
        max_radius = min(H, W) // 2
        mag_lp = cv2.warpPolar(
            mag,
            dsize=(radial_bins, angular_bins),
            center=center,
            maxRadius=max_radius,
            flags=cv2.WARP_POLAR_LOG + cv2.INTER_LINEAR,
        )
        return _normalize(mag_lp) if normalize else mag_lp

    if img.ndim == 3 and img.shape[2] == 3:
        if rgb_global_norm:
            channels = [_single_channel_logpolar(img[:, :, c], normalize=False)
                        for c in range(3)]
            return _normalize(np.stack(channels, axis=0))  # one shared affine map
        channels = [_single_channel_logpolar(img[:, :, c]) for c in range(3)]
        return np.stack(channels, axis=0)  # (3, H, W)
    else:
        return _single_channel_logpolar(img)

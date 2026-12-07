import numpy as np
from numpy import meshgrid
from numpy.fft import fft2, fftshift


def compute_magnitude(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        img = img.astype(np.float32)

    f = fft2(img)
    f_shifted = fftshift(f)
    mag = np.abs(f_shifted)
    return mag


def get_grid(mag: np.ndarray):
    H, W = mag.shape
    cy, cx = H // 2, W // 2
    y = np.arange(H) - cy
    x = np.arange(W) - cx
    xx, yy = meshgrid(x, y)
    radius = np.sqrt(xx**2 + yy**2)
    angles = np.arctan2(yy, xx)
    return radius, angles


def radial_energy_profile(mag: np.ndarray, n_bins: int = 16) -> np.ndarray:
    """Return mean magnitude in radial frequency bins."""
    radius, _ = get_grid(mag)
    max_r = np.sqrt((mag.shape[0] // 2) ** 2 + (mag.shape[1] // 2) ** 2)
    bins = np.linspace(0, max_r, n_bins + 1)
    profile = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (radius >= bins[i]) & (radius < bins[i + 1])
        if mask.sum() > 0:
            profile[i] = mag[mask].mean()

    return profile


def dominant_peak_freq(mag: np.ndarray, n_peaks: int = 3, min_sep: int = 5) -> np.ndarray:
    """Return radial frequencies of distinct magnitude peaks, excluding DC."""
    radius, _ = get_grid(mag)

    m = mag.copy()
    m[radius < 5] = 0  # exclude DC neighborhood
    # Mask Hermitian duplicates, including the mirrored half of the center row.
    cy, cx = m.shape[0] // 2, m.shape[1] // 2
    m[:cy, :] = 0
    m[cy, : cx + 1] = 0

    peaks = []
    for _ in range(n_peaks):
        idx = np.argmax(m)
        if m.ravel()[idx] <= 0:
            peaks.append(0.0)
            continue
        iy, ix = np.unravel_index(idx, m.shape)
        peaks.append(float(radius[iy, ix]))
        m[
            max(0, iy - min_sep) : iy + min_sep + 1,
            max(0, ix - min_sep) : ix + min_sep + 1,
        ] = 0

    return np.array(peaks, dtype=float)


def spectral_centroid(mag: np.ndarray) -> float:
    """Mean radial frequency weighted by magnitude."""
    radius, _ = get_grid(mag)
    centroid = (mag * radius).sum() / (mag.sum() + 1e-10)
    return float(centroid)


def spectral_spread(mag: np.ndarray) -> float:
    """Variance of radial frequency weighted by magnitude."""
    radius, _ = get_grid(mag)
    centroid = spectral_centroid(mag)
    spread = (mag * (radius - centroid) ** 2).sum() / (mag.sum() + 1e-10)
    return float(spread)


def spectral_flatness(mag: np.ndarray) -> float:
    """Geometric mean / arithmetic mean. Near 1 = noise, near 0 = periodic."""
    flat_mag = mag.ravel()
    flat_mag = flat_mag[flat_mag > 0]
    if flat_mag.size == 0:
        # Avoid an empty logarithm for all-zero channels.
        return 0.0
    geo_mean = np.exp(np.mean(np.log(flat_mag)))
    arith_mean = flat_mag.mean()
    return float(geo_mean / (arith_mean + 1e-10))


def peak_to_avg_ratio(mag: np.ndarray) -> float:
    """Max magnitude / mean magnitude (excluding DC)."""
    radius, _ = get_grid(mag)
    dc_mask = radius < 5
    mag_no_dc = mag.copy()
    mag_no_dc[dc_mask] = 0
    return float(mag_no_dc.max() / (mag_no_dc.mean() + 1e-10))


def angular_energy_distribution(mag: np.ndarray, n_bins: int = 18) -> np.ndarray:
    """Return energy in orientation bins folded over 180 degrees."""
    radius, angles = get_grid(mag)

    dc_mask = radius < 5
    mag_no_dc = mag.copy()
    mag_no_dc[dc_mask] = 0

    angles_folded = angles % np.pi
    bins = np.linspace(0, np.pi, n_bins + 1)
    ang_energy = np.zeros(n_bins)

    for i in range(n_bins):
        mask = (angles_folded >= bins[i]) & (angles_folded < bins[i + 1])
        ang_energy[i] = (mag_no_dc[mask] ** 2).sum()

    return ang_energy


def isotropy_ratio(mag: np.ndarray) -> float:
    """Min/max angular energy. Near 1 = isotropic, near 0 = directional."""
    ang_energy = angular_energy_distribution(mag)
    return float(ang_energy.min() / (ang_energy.max() + 1e-10))


def dominant_orientations(mag: np.ndarray, n_top: int = 2) -> np.ndarray:
    """Return dominant orientations in degrees using adjacent-bin suppression."""
    n_bins = 18
    ang_energy = angular_energy_distribution(mag, n_bins=n_bins).copy()
    bin_width = 180.0 / n_bins

    top_bins = []
    for _ in range(n_top):
        b = int(np.argmax(ang_energy))
        if ang_energy[b] <= 0:
            top_bins.append(top_bins[-1] if top_bins else 0)
            continue
        top_bins.append(b)
        ang_energy[(b - 1) % n_bins] = 0
        ang_energy[b] = 0
        ang_energy[(b + 1) % n_bins] = 0

    angles_deg = np.array(top_bins) * bin_width + bin_width / 2
    return angles_deg.astype(float)


def extract_single_channel(mag: np.ndarray) -> np.ndarray:
    """Extract features from a single-channel FFT magnitude spectrum.

    Returns 46 features:
        - Radial energy profile: 16
        - Dominant peak frequencies: 3
        - Angular energy distribution: 18
        - Spectral centroid: 1
        - Spectral spread: 1
        - Spectral flatness: 1
        - Peak-to-average ratio: 1
        - Isotropy ratio: 1
        - Dominant orientations (top 2): 2
        - Angular energy std: 1
        - Angular energy skewness: 1
    """
    radial = radial_energy_profile(mag, n_bins=16)
    peaks = dominant_peak_freq(mag, n_peaks=3)
    ang_dist = angular_energy_distribution(mag, n_bins=18)

    # Distribution moments.
    ang_std = float(np.std(ang_dist))
    ang_mean = np.mean(ang_dist)
    ang_skew = float(np.mean(((ang_dist - ang_mean) / (ang_std + 1e-10)) ** 3))

    scalars = np.array(
        [
            spectral_centroid(mag),
            spectral_spread(mag),
            spectral_flatness(mag),
            peak_to_avg_ratio(mag),
            isotropy_ratio(mag),
            *dominant_orientations(mag, n_top=2),
            ang_std,
            ang_skew,
        ]
    )

    return np.concatenate([radial, peaks, ang_dist, scalars])  # shape: (46,)


def extract_all_features(img: np.ndarray) -> np.ndarray:
    """Extract features from a grayscale image.

    Args:
        img: Grayscale image (H, W).

    Returns:
        Feature vector, shape (46,).
    """
    mag = compute_magnitude(img)
    feats = extract_single_channel(mag)
    return np.nan_to_num(feats, nan=0.0, posinf=1e6, neginf=-1e6)


def extract_all_features_rgb(img: np.ndarray) -> np.ndarray:
    """Extract features from an RGB image — per-channel + cross-channel stats.

    Args:
        img: RGB image (H, W, 3).

    Returns:
        Feature vector, shape (144,).
            - 46 features × 3 channels = 138
            - 6 cross-channel features
    """
    assert img.ndim == 3 and img.shape[2] == 3, "Expected RGB image (H, W, 3)"

    channel_features = []
    channel_mags = []
    for c in range(3):
        mag = compute_magnitude(img[:, :, c])
        channel_mags.append(mag)
        channel_features.append(extract_single_channel(mag))

    # Pairwise spectral correlations.
    r_flat = channel_mags[0].ravel()
    g_flat = channel_mags[1].ravel()
    b_flat = channel_mags[2].ravel()

    def _safe_corr(a, b):
        # Correlation is undefined for a constant channel.
        if a.std() == 0 or b.std() == 0:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    rg_corr = _safe_corr(r_flat, g_flat)
    rb_corr = _safe_corr(r_flat, b_flat)
    gb_corr = _safe_corr(g_flat, b_flat)

    # Relative channel energy.
    energies = [float((m**2).sum()) for m in channel_mags]
    total_e = sum(energies) + 1e-10
    channel_ratios = [e / total_e for e in energies]

    cross_channel = np.array([rg_corr, rb_corr, gb_corr, *channel_ratios])

    feats = np.concatenate([*channel_features, cross_channel])  # shape: (144,)
    # Keep non-finite values out of downstream normalization layers.
    return np.nan_to_num(feats, nan=0.0, posinf=1e6, neginf=-1e6)


FEATURE_GROUPS = {
    "radial":  list(range(0, 19)),                              # 19 feats
    "angular": list(range(19, 37)) + [41, 42, 43, 44, 45],      # 23 feats
    "global":  [37, 38, 39, 40],                                #  4 feats
}


def group_index(groups) -> np.ndarray:
    """Concatenated 46-d indices for the given group names, in original order."""
    idx = []
    for g in groups:
        if g not in FEATURE_GROUPS:
            raise ValueError(
                f"unknown feature group '{g}' (choose from {sorted(FEATURE_GROUPS)})"
            )
        idx.extend(FEATURE_GROUPS[g])
    return np.array(sorted(set(idx)), dtype=np.int64)

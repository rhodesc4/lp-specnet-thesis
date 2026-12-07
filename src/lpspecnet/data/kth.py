"""KTH-TIPS2 discovery, augmentation, and PyTorch dataset support."""

import json
import random
import re
from pathlib import Path
from typing import List, Literal, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from lpspecnet.features.spectral_stats import (extract_all_features, extract_all_features_rgb,
                              group_index)
from lpspecnet.features.logpolar import cartesian_fft, logpolar_fft

SAMPLES = ["a", "b", "c", "d"]


def parse_scale(path) -> int:
    """Extract the KTH-TIPS2 acquisition-scale index from a filename.

    Filenames look like '15a-scale_10_im_1_col.png' -> 10.
    Returns -1 if no scale tag is present (should not happen for KTH-TIPS2).
    """
    m = re.search(r"scale_(\d+)", Path(path).name)
    return int(m.group(1)) if m else -1


def discover_dataset(root: str) -> Tuple[List[str], dict]:
    """Scan the KTH-TIPS2 directory and return material names + file paths."""
    root = Path(root)
    file_index = {}
    materials = sorted([d.name for d in root.iterdir() if d.is_dir()])

    for mat in materials:
        mat_dir = root / mat
        for sample_dir in sorted(mat_dir.iterdir()):
            if not sample_dir.is_dir():
                continue
            name = sample_dir.name.lower()
            sample_letter = name.split("_")[-1]
            if sample_letter not in SAMPLES:
                continue

            images = sorted(
                [
                    p
                    for p in sample_dir.iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg")
                ]
            )
            if images:
                file_index[(mat, sample_letter)] = images

    return materials, file_index


def augment_image(img: np.ndarray, rotate: bool = True) -> np.ndarray:
    """Apply random flips, brightness jitter, and optional rotation before FFT."""
    h, w = img.shape[:2]

    if random.random() > 0.5:
        img = np.fliplr(img).copy()
    if random.random() > 0.5:
        img = np.flipud(img).copy()

    if rotate:
        angle = random.uniform(0, 360)
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    alpha = random.uniform(0.8, 1.2)
    beta = random.uniform(-15, 15)
    img = np.clip(alpha * img + beta, 0, 255).astype(np.float32)

    return img


class KTHTIPS2Dataset(Dataset):
    """PyTorch Dataset for KTH-TIPS2 with FFT preprocessing.

    Args:
        root: Path to KTH-TIPS2 dataset root.
        samples: Which samples to include.
        fft_mode: "cartesian" or "logpolar".
        use_dsp: Whether to return the 80-dim DSP feature vector.
        color_mode: "grayscale" or "rgb".
        dsp_cache_path: Path to precomputed dsp_features.json.
        img_size: Target image size before FFT.
        fft_size: Output size of the FFT spectrum for CNN input.
        augment: Whether to apply data augmentation (True for train, False for test).
        theta_roll_aug: If True (and augment=True and fft_mode="logpolar"),
            additionally roll the log-polar spectrum along the angular axis by a
            random number of bins. A roll along theta is an EXACT image rotation
            (zero interpolation error, unlike warpAffine), and a flip along theta
            is an exact orientation mirror. Never touches the radial axis
            (log-r is not periodic). DSP features are still from the clean image.
        window: Hann-window + mean-removal before the FFT (see preprocess.py).
        scales: Optional list of acquisition-scale indices to KEEP (parsed from
            the 'scale_<N>' filename tag). None = keep all scales (previous
            behavior). Used for the scale-split generalization study.
    """

    def __init__(
        self,
        root: str,
        samples: List[str],
        fft_mode: Literal["cartesian", "logpolar"] = "cartesian",
        use_dsp: bool = True,
        color_mode: Literal["grayscale", "rgb"] = "grayscale",
        dsp_cache_path: str = None,
        img_size: int = 200,
        fft_size: int = 200,
        augment: bool = False,
        compute_spectrum: bool = True,
        theta_roll_aug: bool = False,
        window: bool = False,
        scales: List[int] = None,
        aug_rotate: bool = True,
        dsp_groups: List[str] = None,
    ):
        super().__init__()
        self.root = Path(root)
        self.fft_mode = fft_mode
        self.use_dsp = use_dsp
        self.color_mode = color_mode
        self.img_size = img_size
        self.fft_size = fft_size
        self.augment = augment
        self.compute_spectrum = compute_spectrum
        self.theta_roll_aug = theta_roll_aug
        self.window = window
        self.aug_rotate = aug_rotate
        self._warned_cache_miss = False

        # Optional Table I feature-group selection for grayscale statistics.
        self._dsp_index = None
        if dsp_groups:
            if color_mode == "rgb":
                raise ValueError(
                    "dsp_groups is only defined for the 46-d grayscale feature "
                    "vector, not the 144-d RGB one."
                )
            self._dsp_index = group_index(dsp_groups)

        self.materials, file_index = discover_dataset(root)
        self.mat_to_idx = {m: i for i, m in enumerate(self.materials)}
        self.num_classes = len(self.materials)

        # Load precomputed statistics when available.
        self.dsp_cache = None
        if use_dsp and dsp_cache_path and Path(dsp_cache_path).exists():
            with open(dsp_cache_path, "r") as f:
                self.dsp_cache = json.load(f)
            print(f"  Loaded precomputed DSP features ({len(self.dsp_cache)} images)")
            # Validate dimensions before training.
            expected = 144 if color_mode == "rgb" else 46
            first = next(iter(self.dsp_cache.values()))
            assert len(first) == expected, (
                f"DSP cache dim {len(first)} != expected {expected} for "
                f"color_mode={color_mode}. Regenerate the cache with "
                f"precompute_dsp.py --color_mode {color_mode}."
            )

        # Collect image paths and labels.
        self.items = []
        for mat in self.materials:
            for s in samples:
                key = (mat, s)
                if key in file_index:
                    label = self.mat_to_idx[mat]
                    for p in file_index[key]:
                        self.items.append((p, label))

        # Optional acquisition-scale filter.
        if scales is not None:
            keep = set(int(s) for s in scales)
            before = len(self.items)
            self.items = [
                (p, lbl) for (p, lbl) in self.items if parse_scale(p) in keep
            ]
            hist = {}
            for p, _ in self.items:
                sc = parse_scale(p)
                hist[sc] = hist.get(sc, 0) + 1
            print(
                f"  Scale filter {sorted(keep)}: {before} -> {len(self.items)} "
                f"images (per-scale: {dict(sorted(hist.items()))})"
            )

        aug_str = ""
        if augment:
            aug_str = " +aug(full)" if aug_rotate else " +aug(norot)"
        cache_str = " (cached)" if self.dsp_cache else ""
        if self._dsp_index is not None:
            self.dsp_dim = len(self._dsp_index)
        else:
            self.dsp_dim = 144 if color_mode == "rgb" else 46
        print(
            f"  Dataset: {len(self.items)} images, {self.num_classes} classes, "
            f"samples={samples}, mode={fft_mode}, color={color_mode}, "
            f"dsp={use_dsp} ({self.dsp_dim}-dim){cache_str}{aug_str}"
        )

    def __len__(self):
        return len(self.items)

    def _load_image(self, path: Path) -> np.ndarray:
        """Load image as grayscale or RGB numpy array, resized to self.img_size."""
        img = Image.open(path)
        if self.color_mode == "grayscale":
            img = ImageOps.grayscale(img)
        else:
            img = img.convert("RGB")
        if img.size != (self.img_size, self.img_size):
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        return np.array(img, dtype=np.float32)

    def _load_gray(self, path: Path) -> np.ndarray:
        """Load as grayscale for DSP features (always grayscale regardless of color_mode)."""
        img = Image.open(path)
        img = ImageOps.grayscale(img)
        if img.size != (self.img_size, self.img_size):
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        return np.array(img, dtype=np.float32)

    def __getitem__(self, idx) -> dict:
        path, label = self.items[idx]
        result = {"label": torch.tensor(label, dtype=torch.long)}

        # Spectrum branch.
        if self.compute_spectrum:
            img = self._load_image(path)

            if self.augment:
                img = augment_image(img, rotate=self.aug_rotate)

            if self.fft_mode == "logpolar":
                spectrum = logpolar_fft(
                    img,
                    angular_bins=self.fft_size,
                    radial_bins=self.fft_size,
                    window=self.window,
                )
            else:
                spectrum = cartesian_fft(img, output_size=self.fft_size, window=self.window)

            # Theta rolls and flips are exact in log-polar coordinates.
            if (self.augment and self.theta_roll_aug
                    and self.fft_mode == "logpolar"):
                shift = random.randint(0, spectrum.shape[-2] - 1)
                spectrum = np.roll(spectrum, shift, axis=-2)
                if random.random() > 0.5:
                    spectrum = np.flip(spectrum, axis=-2).copy()

            # Add the channel dimension for grayscale spectra.
            if spectrum.ndim == 2:
                spectrum_tensor = torch.from_numpy(spectrum).unsqueeze(0)
            else:
                spectrum_tensor = torch.from_numpy(spectrum)
            result["spectrum"] = spectrum_tensor

        if self.use_dsp:
            # Use cached statistics when available.
            rel_path = str(path.relative_to(self.root))
            if self.dsp_cache and rel_path in self.dsp_cache:
                dsp_features = np.array(self.dsp_cache[rel_path], dtype=np.float32)
            elif self.color_mode == "rgb":
                if self.dsp_cache is not None and not self._warned_cache_miss:
                    print("  WARNING: DSP cache miss — recomputing features on the "
                          "fly every epoch (regenerate the cache for this split).")
                    self._warned_cache_miss = True
                # Statistics always use the unaugmented image.
                rgb_img = self._load_image(path)
                dsp_features = extract_all_features_rgb(rgb_img)
            else:
                gray_img = self._load_gray(path)
                dsp_features = extract_all_features(gray_img)
            if self._dsp_index is not None:
                dsp_features = dsp_features[self._dsp_index]
            result["dsp"] = torch.from_numpy(dsp_features).float()

        return result


def get_fold_splits(test_sample: str) -> Tuple[List[str], List[str]]:
    """Return (train_samples, test_samples) for leave-one-sample-out CV."""
    train_samples = [s for s in SAMPLES if s != test_sample]
    return train_samples, [test_sample]

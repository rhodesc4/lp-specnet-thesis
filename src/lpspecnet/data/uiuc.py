"""UIUCTex discovery, stratified splits, and PyTorch dataset support.

Expected layout (after merging the train/valid halves into one pool per class):

    <root>/
        UIUC01_bark1/     (40 images)
        UIUC02_bark2/
        ...
        UIUC25_plaid/

Class labels come from folder names. Images are center-cropped before resizing.
"""

import random
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from lpspecnet.data.kth import augment_image
from lpspecnet.features.spectral_stats import (extract_all_features, extract_all_features_rgb,
                              group_index)
from lpspecnet.features.logpolar import cartesian_fft, logpolar_fft

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def discover_uiuc(root: str) -> Tuple[List[str], List[Tuple[Path, int]]]:
    """Scan the UIUC root; return (class_names, [(path, label), ...])."""
    root = Path(root)
    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if not class_dirs:
        raise RuntimeError(f"No class folders found under {root}")
    class_names = [d.name for d in class_dirs]

    items: List[Tuple[Path, int]] = []
    for label, d in enumerate(class_dirs):
        imgs = sorted([p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS])
        for p in imgs:
            items.append((p, label))
    return class_names, items


def center_square_crop(arr: np.ndarray) -> np.ndarray:
    """Crop the largest centered square so a later resize preserves aspect ratio."""
    h, w = arr.shape[:2]
    s = min(h, w)
    top = (h - s) // 2
    left = (w - s) // 2
    return arr[top : top + s, left : left + s]


def load_gray_square(path: Path, img_size: int) -> np.ndarray:
    """Load grayscale, center-square-crop, resize to (img_size, img_size). float32 in [0, 255]."""
    img = Image.open(path)
    img = ImageOps.grayscale(img)
    arr = np.array(img, dtype=np.float32)
    arr = center_square_crop(arr)
    arr = cv2.resize(arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return arr


def load_rgb_square(path: Path, img_size: int) -> np.ndarray:
    """Load RGB, center-square-crop, resize to (img_size, img_size).

    Returns (H, W, 3) float32 in [0, 255] — preprocess.cartesian_fft/logpolar_fft
    handle the 3-channel case (per-channel FFT, channels-first output).
    """
    img = Image.open(path).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    arr = center_square_crop(arr)
    arr = cv2.resize(arr, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return arr


def stratified_split(items, n_train_per_class: int, seed: int):
    """Create a seeded, per-class train/test split."""
    by_class = defaultdict(list)
    for it in items:
        by_class[it[1]].append(it)

    rng = random.Random(seed)
    train, test = [], []
    for _label, lst in by_class.items():
        lst = lst[:]  # copy before shuffling
        rng.shuffle(lst)
        train.extend(lst[:n_train_per_class])
        test.extend(lst[n_train_per_class:])
    return train, test


def precompute_dsp_cache(items, img_size: int, color_mode: str = "grayscale") -> dict:
    """Cache clean-image statistics by path (46-D grayscale or 144-D RGB)."""
    cache = {}
    bad = []
    for path, _ in items:
        if color_mode == "rgb":
            arr = load_rgb_square(path, img_size)
            feats = extract_all_features_rgb(arr).astype(np.float32)
        else:
            arr = load_gray_square(path, img_size)
            feats = extract_all_features(arr).astype(np.float32)
        if not np.isfinite(feats).all():
            # Sanitize invalid values and report affected paths.
            bad.append(str(path))
            feats = np.nan_to_num(feats, nan=0.0, posinf=1e6, neginf=-1e6)
        cache[str(path)] = feats
    if bad:
        print(f"  [dsp_cache] WARNING: {len(bad)} images had non-finite features "
              f"(sanitized). First offenders: {bad[:10]}")
    max_abs = max(float(np.abs(v).max()) for v in cache.values()) if cache else 0.0
    print(f"  [dsp_cache] {len(cache)} vectors, max |feature| = {max_abs:.3e}")
    return cache


class UIUCDataset(Dataset):
    """PyTorch Dataset for UIUCTex with the shared FFT/DSP preprocessing.

    Args:
        items: list of (path, label) for THIS split (train or test).
        fft_mode: "cartesian" or "logpolar".
        use_dsp: whether to return the DSP feature vector.
        dsp_cache: optional {str(path): np.ndarray} of precomputed features.
        img_size: image size after square-crop + resize.
        fft_size: output size of the FFT spectrum fed to the CNN.
        augment: apply augmentation before FFT (True for train, False for test).
        compute_spectrum: skip the FFT entirely when False (DSP-only runs).
    """

    def __init__(
        self,
        items,
        fft_mode: str = "cartesian",
        use_dsp: bool = True,
        dsp_cache: dict = None,
        img_size: int = 200,
        fft_size: int = 200,
        augment: bool = False,
        compute_spectrum: bool = True,
        theta_roll_aug: bool = False,
        window: bool = False,
        color_mode: str = "grayscale",
        rgb_global_norm: bool = False,
        aug_rotate: bool = True,
        dsp_groups=None,
    ):
        super().__init__()
        self.items = items
        self.fft_mode = fft_mode
        self.use_dsp = use_dsp
        self.dsp_cache = dsp_cache
        self.img_size = img_size
        self.fft_size = fft_size
        self.augment = augment
        self.compute_spectrum = compute_spectrum
        self.theta_roll_aug = theta_roll_aug
        self.window = window
        self.color_mode = color_mode
        self.rgb_global_norm = rgb_global_norm
        self.aug_rotate = aug_rotate
        # Optional Table I feature-group selection for grayscale statistics.
        self._dsp_index = None
        if dsp_groups:
            if color_mode == "rgb":
                raise ValueError(
                    "dsp_groups is only defined for the 46-d grayscale feature "
                    "vector, not the 144-d RGB one."
                )
            self._dsp_index = group_index(dsp_groups)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx) -> dict:
        path, label = self.items[idx]
        result = {"label": torch.tensor(label, dtype=torch.long)}

        # Spectrum branch.
        if self.compute_spectrum:
            if self.color_mode == "rgb":
                img = load_rgb_square(path, self.img_size)
            else:
                img = load_gray_square(path, self.img_size)
            if self.augment:
                img = augment_image(img, rotate=self.aug_rotate)
            if self.fft_mode == "logpolar":
                spectrum = logpolar_fft(
                    img,
                    angular_bins=self.fft_size,
                    radial_bins=self.fft_size,
                    window=self.window,
                    rgb_global_norm=self.rgb_global_norm,
                )
            else:
                spectrum = cartesian_fft(img, output_size=self.fft_size, window=self.window,
                                         rgb_global_norm=self.rgb_global_norm)

            # Theta rolls and flips are exact in log-polar coordinates.
            if (self.augment and self.theta_roll_aug
                    and self.fft_mode == "logpolar"):
                shift = random.randint(0, spectrum.shape[-2] - 1)
                spectrum = np.roll(spectrum, shift, axis=-2)
                if random.random() > 0.5:
                    spectrum = np.flip(spectrum, axis=-2).copy()

            # Add the channel dimension for grayscale spectra.
            if spectrum.ndim == 2:
                spectrum = spectrum[None]
            result["spectrum"] = torch.from_numpy(spectrum)

        # Statistics always use the clean image.
        if self.use_dsp:
            key = str(path)
            if self.dsp_cache is not None and key in self.dsp_cache:
                feat = self.dsp_cache[key]
            elif self.color_mode == "rgb":
                feat = extract_all_features_rgb(load_rgb_square(path, self.img_size))
            else:
                feat = extract_all_features(load_gray_square(path, self.img_size))
            feat = np.asarray(feat, dtype=np.float32)
            if self._dsp_index is not None:
                feat = feat[self._dsp_index]
            result["dsp"] = torch.from_numpy(feat).float()

        return result

"""Dataset loaders used by LP-SpecNet experiments."""

from lpspecnet.data.dtd import load_dtd_split, load_dtd_split_with_val
from lpspecnet.data.kth import KTHTIPS2Dataset, get_fold_splits
from lpspecnet.data.outex import load_outex
from lpspecnet.data.uiuc import UIUCDataset

__all__ = [
    "KTHTIPS2Dataset",
    "UIUCDataset",
    "get_fold_splits",
    "load_dtd_split",
    "load_dtd_split_with_val",
    "load_outex",
]

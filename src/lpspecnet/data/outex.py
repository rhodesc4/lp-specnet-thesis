"""Outex TC10 split and rotation-metadata parsing.

Outex_TC_00010 ships a FIXED train/test split defined by text files, not a
folder-per-class layout:

  - classes.txt : "<name> <classID> <group>"          (24 classes; 1st line = count)
  - train.txt   : "<file>.bmp <classID>"              (480 imgs, ALL at 0 deg)
  - test.txt    : "<file>.bmp <classID>"              (3840 imgs, 8 unseen angles)
  - defs.txt    : "<file>.bmp <illum> <dpi> <angle>"  (per-image angles)

Images live in <root>/images/*.bmp (128x128 grayscale for the "-r" suite).

"""

from pathlib import Path
from typing import Dict, List, Tuple


def _locate(root: Path, name: str) -> Path:
    """Find a split/def file, tolerating the common 000/ subfolder layout."""
    for c in [root / name, root / "000" / name, root / "001" / name]:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not find {name} under {root} (looked in root and 000/). "
        f"Pass an explicit --{name.split('.')[0]} path if your layout differs."
    )


def parse_classes(path) -> List[str]:
    """Return class names indexed by classID."""
    lines = Path(path).read_text().strip().splitlines()
    entries = lines[1:]  # first line is the count
    names = [None] * len(entries)
    for line in entries:
        parts = line.split()
        names[int(parts[1])] = parts[0]
    return names


def parse_split(path) -> List[Tuple[str, int]]:
    """Return [(filename, label), ...] from train.txt / test.txt (skips count header)."""
    lines = Path(path).read_text().strip().splitlines()
    items = []
    for line in lines[1:]:
        parts = line.split()
        if len(parts) >= 2:
            items.append((parts[0], int(parts[1])))
    return items


def parse_defs(path) -> Dict[str, int]:
    """Return {filename: angle_degrees} for every image."""
    lines = Path(path).read_text().strip().splitlines()
    angles = {}
    for line in lines[1:]:
        parts = line.split()
        if len(parts) >= 4:
            angles[parts[0]] = int(parts[3])
    return angles


def load_outex(
    root: str,
    images_dir: str = None,
    train_list: str = None,
    test_list: str = None,
    classes_file: str = None,
    defs_file: str = None,
):
    """Parse an Outex TC10 root.

    Returns:
        class_names : list[str]
        train_items : list[(Path, label)]   (all 0 deg)
        test_items  : list[(Path, label)]   (8 unseen angles)
        test_angles : list[int] aligned with test_items order
    """
    root = Path(root)
    images_dir = Path(images_dir) if images_dir else root / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"images/ not found at {images_dir}")

    classes_path = Path(classes_file) if classes_file else _locate(root, "classes.txt")
    train_path = Path(train_list) if train_list else _locate(root, "train.txt")
    test_path = Path(test_list) if test_list else _locate(root, "test.txt")
    defs_path = Path(defs_file) if defs_file else _locate(root, "defs.txt")

    class_names = parse_classes(classes_path)
    train_raw = parse_split(train_path)
    test_raw = parse_split(test_path)
    angle_map = parse_defs(defs_path)

    train_items = [(images_dir / fn, lbl) for fn, lbl in train_raw]
    test_items = [(images_dir / fn, lbl) for fn, lbl in test_raw]
    test_angles = [angle_map[fn] for fn, _ in test_raw]

    return class_names, train_items, test_items, test_angles

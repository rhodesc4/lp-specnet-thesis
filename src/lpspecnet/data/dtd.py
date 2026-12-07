"""DTD split parsing utilities.

Expected layout after extracting dtd-r1.0.1.tar.gz:

    <root>/
        images/
            banded/     banded_0002.jpg ...
            blotchy/
            ...
        labels/
            train1.txt  val1.txt  test1.txt      (each line: "banded/banded_0002.jpg")
            train2.txt  val2.txt  test2.txt
            ...  through 10
"""

from pathlib import Path
from typing import List, Tuple

IMG_EXTS = (".jpg", ".jpeg", ".png")


def discover_classes(root: Path) -> List[str]:
    """The 47 class names, taken from the image/ subfolders (sorted, stable order)."""
    images_dir = root / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"images/ not found at {images_dir}")
    classes = sorted([d.name for d in images_dir.iterdir() if d.is_dir()])
    if not classes:
        raise RuntimeError(f"No class folders under {images_dir}")
    return classes


def parse_split_file(path: Path, class_to_idx: dict, images_dir: Path) -> List[Tuple[Path, int]]:
    """Parse one split file. Each line is '<class>/<file>.jpg'."""
    items = []
    for line in Path(path).read_text().strip().splitlines():
        line = line.strip()
        if not line:
            continue
        cls = line.split("/")[0]
        if cls not in class_to_idx:
            raise KeyError(f"Unknown class '{cls}' in {path}")
        items.append((images_dir / line, class_to_idx[cls]))
    return items


def load_dtd_split(root: str, split: int, use_val_in_train: bool = True):
    """Load one of DTD's ten predefined splits.

    Args:
        root: DTD root (contains images/ and labels/)
        split: 1..10
        use_val_in_train: fold the val partition into training (standard practice),
            giving 80 train / 40 test images per class.

    Returns:
        class_names, train_items, test_items
    """
    root = Path(root)
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not labels_dir.exists():
        raise FileNotFoundError(f"labels/ not found at {labels_dir}")

    class_names = discover_classes(root)
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    train_items = parse_split_file(labels_dir / f"train{split}.txt", class_to_idx, images_dir)
    if use_val_in_train:
        train_items += parse_split_file(labels_dir / f"val{split}.txt", class_to_idx, images_dir)
    test_items = parse_split_file(labels_dir / f"test{split}.txt", class_to_idx, images_dir)

    return class_names, train_items, test_items


def load_dtd_split_with_val(root: str, split: int):
    """Load one DTD split with a separate validation partition.

    Returns:
        class_names, train_items, val_items, test_items
    """
    root = Path(root)
    images_dir = root / "images"
    labels_dir = root / "labels"

    class_names = discover_classes(root)
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    train_items = parse_split_file(labels_dir / f"train{split}.txt", class_to_idx, images_dir)
    val_items = parse_split_file(labels_dir / f"val{split}.txt", class_to_idx, images_dir)
    test_items = parse_split_file(labels_dir / f"test{split}.txt", class_to_idx, images_dir)

    return class_names, train_items, val_items, test_items

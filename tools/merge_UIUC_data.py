import shutil
from pathlib import Path

# EDIT THESE TWO PATHS
src_root = Path("./Splited")  # folder containing train/ and valid/
dst_root = Path("./UIUCTex_merged")  # new merged dataset goes here

split_dirs = ["train", "valid"]  # adjust if yours are named differently (e.g. "test")

dst_root.mkdir(parents=True, exist_ok=True)
counts = {}

for split in split_dirs:
    split_path = src_root / split
    if not split_path.exists():
        print(f"!! skipping missing split: {split_path}")
        continue

    for class_dir in sorted(split_path.iterdir()):
        if not class_dir.is_dir():
            continue

        out_dir = dst_root / class_dir.name  # e.g. UIUCTex_merged/UIUC01_bark
        out_dir.mkdir(exist_ok=True)

        for img in sorted(class_dir.iterdir()):
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            # prefix with split to avoid train/valid filename collisions
            new_name = f"{split}_{img.name}"
            shutil.copy2(img, out_dir / new_name)
            counts[class_dir.name] = counts.get(class_dir.name, 0) + 1

print(f"\nMerged into {dst_root}")
print(f"Classes: {len(counts)}")
for cls in sorted(counts):
    print(f"  {cls}: {counts[cls]} images")

total = sum(counts.values())
print(f"Total images: {total}")

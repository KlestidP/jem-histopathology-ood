"""
Prepare NCT-CRC-HE-100K for 9-class classification with train/val split.

Option A (preferred): Use NCT-CRC-HE-100K as train, CRC-VAL-HE-7K as val.
    These come from different patients (86 vs 50), so this is patient-independent.

Option B (fallback): Create an 80/20 image-level split from NCT-CRC-HE-100K.
    No patient IDs in filenames, so patient-wise split is not possible.
    Still valid since the dataset has 86 patients with many patches each.

Usage:
    # Option A: with separate validation set
    python prepare_nct_crc_9class.py \
        --train-src /path/to/NCT-CRC-HE-100K \
        --val-src /path/to/CRC-VAL-HE-7K \
        --out-root /path/to/nct_crc_9class

    # Option B: split from training set only
    python prepare_nct_crc_9class.py \
        --train-src /path/to/NCT-CRC-HE-100K \
        --out-root /path/to/nct_crc_9class \
        --val-ratio 0.2

Output structure (ImageFolder format):
    out_root/
        train/
            ADI/  BACK/  DEB/  LYM/  MUC/  MUS/  NORM/  STR/  TUM/
        val/
            ADI/  BACK/  DEB/  LYM/  MUC/  MUS/  NORM/  STR/  TUM/

Uses symlinks to avoid copying ~7GB of data.
"""

import argparse
import os
import random
from pathlib import Path


CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def create_symlink_split(train_src: Path, out_root: Path, val_ratio: float, seed: int):
    """Create train/val split using symlinks from a single source directory."""
    random.seed(seed)

    train_dir = out_root / "train"
    val_dir = out_root / "val"

    total_train = 0
    total_val = 0

    for cls in CLASSES:
        src_cls = train_src / cls
        if not src_cls.is_dir():
            print(f"  WARNING: class folder {src_cls} not found, skipping")
            continue

        images = sorted([f for f in src_cls.iterdir() if f.suffix.lower() in (".tif", ".png", ".jpg", ".jpeg")])
        random.shuffle(images)

        n_val = int(len(images) * val_ratio)
        val_images = images[:n_val]
        train_images = images[n_val:]

        # Create class directories
        (train_dir / cls).mkdir(parents=True, exist_ok=True)
        (val_dir / cls).mkdir(parents=True, exist_ok=True)

        # Create symlinks
        for img in train_images:
            link = train_dir / cls / img.name
            if not link.exists():
                os.symlink(img.resolve(), link)

        for img in val_images:
            link = val_dir / cls / img.name
            if not link.exists():
                os.symlink(img.resolve(), link)

        total_train += len(train_images)
        total_val += len(val_images)
        print(f"  {cls}: {len(train_images)} train, {len(val_images)} val")

    return total_train, total_val


def create_symlink_from_separate(train_src: Path, val_src: Path, out_root: Path):
    """Create train/val structure using symlinks from two separate source directories."""
    train_dir = out_root / "train"
    val_dir = out_root / "val"

    total_train = 0
    total_val = 0

    for cls in CLASSES:
        # Training set
        src_train_cls = train_src / cls
        if src_train_cls.is_dir():
            (train_dir / cls).mkdir(parents=True, exist_ok=True)
            images = [f for f in src_train_cls.iterdir() if f.suffix.lower() in (".tif", ".png", ".jpg", ".jpeg")]
            for img in images:
                link = train_dir / cls / img.name
                if not link.exists():
                    os.symlink(img.resolve(), link)
            total_train += len(images)
            n_train = len(images)
        else:
            n_train = 0

        # Validation set
        src_val_cls = val_src / cls
        if src_val_cls.is_dir():
            (val_dir / cls).mkdir(parents=True, exist_ok=True)
            images = [f for f in src_val_cls.iterdir() if f.suffix.lower() in (".tif", ".png", ".jpg", ".jpeg")]
            for img in images:
                link = val_dir / cls / img.name
                if not link.exists():
                    os.symlink(img.resolve(), link)
            total_val += len(images)
            n_val = len(images)
        else:
            n_val = 0

        print(f"  {cls}: {n_train} train, {n_val} val")

    return total_train, total_val


def main():
    parser = argparse.ArgumentParser(description="Prepare NCT-CRC-HE for 9-class classification")
    parser.add_argument("--train-src", type=str, required=True,
                        help="Path to NCT-CRC-HE-100K (contains ADI/, BACK/, etc.)")
    parser.add_argument("--val-src", type=str, default=None,
                        help="Path to CRC-VAL-HE-7K (optional; if not provided, splits from train-src)")
    parser.add_argument("--out-root", type=str, required=True,
                        help="Output directory (will create train/ and val/ subdirectories)")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="Fraction for val split (only used if --val-src is not provided)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_src = Path(args.train_src).resolve()
    out_root = Path(args.out_root).resolve()

    print(f"Train source: {train_src}")
    print(f"Output root: {out_root}")

    # Verify source exists
    if not train_src.is_dir():
        raise RuntimeError(f"Train source not found: {train_src}")

    # Verify class folders exist
    found_classes = [c for c in CLASSES if (train_src / c).is_dir()]
    print(f"Found {len(found_classes)}/9 class folders: {found_classes}")
    if len(found_classes) < 9:
        missing = [c for c in CLASSES if c not in found_classes]
        print(f"  WARNING: Missing classes: {missing}")

    if args.val_src:
        val_src = Path(args.val_src).resolve()
        if not val_src.is_dir():
            raise RuntimeError(f"Val source not found: {val_src}")
        print(f"Val source: {val_src} (patient-independent)")
        print(f"\nCreating symlinks (Option A: separate val set)...")
        n_train, n_val = create_symlink_from_separate(train_src, val_src, out_root)
    else:
        print(f"Val ratio: {args.val_ratio} (image-level split, seed={args.seed})")
        print(f"\nCreating symlinks (Option B: split from train)...")
        n_train, n_val = create_symlink_split(train_src, out_root, args.val_ratio, args.seed)

    print(f"\nDone. Total: {n_train} train, {n_val} val")
    print(f"Output: {out_root}")
    print(f"  {out_root}/train/ ({n_train} images)")
    print(f"  {out_root}/val/ ({n_val} images)")


if __name__ == "__main__":
    main()

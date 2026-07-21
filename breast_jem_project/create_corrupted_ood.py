"""Create corrupted versions of NCT-CRC val images for near-OOD evaluation.

Usage:
    python create_corrupted_ood.py /path/to/nct_crc_9class/val /path/to/output

Creates four corruption types (200 images per class each):
  - gaussian_noise: additive Gaussian noise (sigma=0.15)
  - blur: Gaussian blur (radius=5)
  - stain_shift: per-channel color scaling to simulate H&E batch effects
  - brightness: random brightness shift (+/- 80 intensity)

Each corruption produces an ImageFolder-compatible directory.
"""

import os
import sys
import random

import numpy as np
from PIL import Image, ImageFilter


def gaussian_noise(img, severity=0.15):
    arr = np.array(img).astype(np.float32) / 255.0
    noise = np.random.normal(0, severity, arr.shape)
    arr = np.clip(arr + noise, 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8))


def gaussian_blur(img, radius=5):
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def stain_shift(img, factor=0.5):
    """Simulate H&E stain variation by random per-channel scaling."""
    arr = np.array(img).astype(np.float32)
    scales = 1.0 + factor * (np.random.rand(3) - 0.5)
    arr = arr * scales[None, None, :]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def brightness_shift(img, delta=80):
    arr = np.array(img).astype(np.float32)
    arr = arr + delta * (2 * random.random() - 1)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


CORRUPTIONS = {
    "gaussian_noise": lambda img: gaussian_noise(img, 0.15),
    "blur": lambda img: gaussian_blur(img, 5),
    "stain_shift": lambda img: stain_shift(img, 0.5),
    "brightness": lambda img: brightness_shift(img, 80),
}


def main():
    if len(sys.argv) < 3:
        print("Usage: python create_corrupted_ood.py <src_val_dir> <dst_dir>")
        sys.exit(1)

    src = sys.argv[1]
    dst = sys.argv[2]
    per_class = int(sys.argv[3]) if len(sys.argv) > 3 else 200

    np.random.seed(42)
    random.seed(42)

    for corruption_name, fn in CORRUPTIONS.items():
        out_dir = os.path.join(dst, corruption_name)
        print(f"Creating {corruption_name}...")
        total = 0
        for class_dir in sorted(os.listdir(src)):
            class_path = os.path.join(src, class_dir)
            if not os.path.isdir(class_path):
                continue
            out_class = os.path.join(out_dir, class_dir)
            os.makedirs(out_class, exist_ok=True)
            files = sorted(os.listdir(class_path))[:per_class]
            for fname in files:
                fpath = os.path.join(class_path, fname)
                try:
                    img = Image.open(fpath).convert("RGB")
                    corrupted = fn(img)
                    corrupted.save(os.path.join(out_class, fname))
                    total += 1
                except Exception as e:
                    print(f"  [warn] {fpath}: {e}")
        print(f"  -> {out_dir} ({total} images)")


if __name__ == "__main__":
    main()

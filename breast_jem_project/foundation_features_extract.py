"""Extract penultimate features from a histopathology foundation model over an
ImageFolder dataset, save to .npz for downstream OOD evaluation.

Usage:
    python foundation_features_extract.py \\
        --model phikon-v2 \\
        --data /path/to/nct_crc_9class/train \\
        --output summary/phikon_v2/nct_train.npz

Supported --model values:
    phikon-v2   owkin/phikon-v2    (ungated; default, used in this thesis)
    phikon      owkin/phikon       (ungated; older Owkin model)
    uni         MahmoodLab/UNI     (gated, needs HF approval)

Output npz keys:
    features    (N, D) float32
    labels      (N,) int64
    class_names list of strings
    model       string (the --model argument)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


SUPPORTED_MODELS = {
    "phikon-v2": "owkin/phikon-v2",
    "phikon":    "owkin/phikon",
    "uni":       "MahmoodLab/UNI",
}


def load_model_and_transform(name: str):
    """Load the HF model + image processor, build a torchvision transform
    that matches the processor's expected normalisation."""
    from transformers import AutoImageProcessor, AutoModel
    hf_id = SUPPORTED_MODELS[name]
    print(f"Loading {hf_id}...")

    processor = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id)

    mean = processor.image_mean
    std  = processor.image_std
    if isinstance(processor.size, dict):
        size = processor.size.get("height") or processor.size.get("shortest_edge") or 224
    else:
        size = int(processor.size)

    # Resize then center-crop to the exact target size; matches the
    # AutoImageProcessor's default preprocessing.
    tf = transforms.Compose([
        transforms.Resize(int(size * 256 / 224)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return model, tf, size


@torch.no_grad()
def extract(model, loader, device):
    """Run model forward on the loader and return (features, labels) on CPU."""
    model.eval()
    feats, labels = [], []
    for x, y in tqdm(loader, desc="extracting"):
        x = x.to(device, non_blocking=True)
        out = model(pixel_values=x)
        # Use CLS token (index 0) from last_hidden_state for ViT-family models.
        hs = out.last_hidden_state
        f = hs[:, 0, :].float().cpu().numpy()
        feats.append(f)
        labels.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labels)


def main():
    ap = argparse.ArgumentParser(description="Extract foundation-model features from an ImageFolder.")
    ap.add_argument("--model", default="phikon-v2", choices=list(SUPPORTED_MODELS))
    ap.add_argument("--data",   required=True, help="ImageFolder root (train/ or val/ level).")
    ap.add_argument("--output", required=True, help="Output .npz path.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true", default=True,
                    help="Use autocast FP16 for forward (default on).")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    args = ap.parse_args()

    model, tf, size = load_model_and_transform(args.model)
    print(f"Input image size: {size}")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model.to(device)

    data = datasets.ImageFolder(args.data, transform=tf)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    print(f"Dataset: {len(data)} images, {len(data.classes)} classes → {data.classes}")

    if args.amp and device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            features, labels = extract(model, loader, device)
    else:
        features, labels = extract(model, loader, device)

    features = features.astype(np.float32)
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out,
             features=features,
             labels=labels,
             class_names=np.array(data.classes, dtype=object),
             model=args.model)
    print(f"Saved {features.shape} features → {out}")


if __name__ == "__main__":
    main()

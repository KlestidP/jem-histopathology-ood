"""
Model Soups (Wortsman et al., 2022) + Isotonic/Platt Calibration.

Averages weights from multiple seed checkpoints into a single model
(zero inference cost overhead vs ensemble). Also evaluates isotonic
regression and Platt scaling as alternatives to temperature scaling.

Usage:
    python model_soup.py \
        --checkpoints runs_phase5_jem_classweights/*/best_model.pt \
        --data-root /path/to/breakhis_binary_patient \
        --output soup_results/jem_classweights \
        --device cuda
"""

import argparse
import json
import os
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


# ------------------------------------------------------------------
# Model (must match main.py)
# ------------------------------------------------------------------
def apply_spectral_norm(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if name.endswith(".fc") or name == "fc":
                continue
            try:
                nn.utils.spectral_norm(module)
            except Exception:
                pass


class ResNetJEM(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = False, use_spectral_norm: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_feats, num_classes)
        if use_spectral_norm:
            apply_spectral_norm(self.backbone)

    def forward(self, x):
        return self.backbone(x)


# ------------------------------------------------------------------
# Model soup: average state dicts
# ------------------------------------------------------------------
def make_soup(ckpt_paths, device):
    """Load N checkpoints and average their weights into one model."""
    state_dicts = []
    meta = None

    for path in ckpt_paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt.get("ema", ckpt.get("model"))
        state_dicts.append(sd)
        if meta is None:
            meta = {
                "classes": ckpt.get("classes", []),
                "args": ckpt.get("args", {}),
            }

    # Average all parameters
    avg_sd = {}
    for key in state_dicts[0]:
        tensors = [sd[key].float() for sd in state_dicts]
        avg_sd[key] = torch.stack(tensors).mean(dim=0)

    num_classes = len(meta["classes"])
    use_sn = meta["args"].get("spectral_norm", False)

    model = ResNetJEM(num_classes=num_classes, pretrained=False, use_spectral_norm=use_sn)
    model.load_state_dict(avg_sd, strict=True)
    model.to(device)
    model.eval()

    print(f"  Soup of {len(ckpt_paths)} models, spectral_norm={use_sn}")
    return model, meta["classes"], num_classes


# ------------------------------------------------------------------
# Calibration methods
# ------------------------------------------------------------------
def compute_ece(labels, probs, preds, n_bins=15):
    """Expected Calibration Error."""
    confidences = probs.max(axis=1)
    correct = (preds == labels).astype(float)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)
    return ece / len(labels)


def compute_brier(labels, probs, num_classes):
    """Brier score (lower is better)."""
    one_hot = np.eye(num_classes)[labels]
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def temperature_scaling(logits, labels):
    """Grid search for best temperature."""
    best_T, best_nll = 1.0, float("inf")
    for T in np.concatenate([np.arange(0.1, 3.0, 0.05), np.arange(3.0, 10.0, 0.5)]):
        scaled = logits / T
        shifted = scaled - scaled.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        nll = -log_probs[np.arange(len(labels)), labels].mean()
        if nll < best_nll:
            best_nll = nll
            best_T = T
    return best_T


def isotonic_calibration(logits, labels):
    """Isotonic regression calibration (Niculescu-Mizil & Caruana, 2005).
    For binary: fit isotonic regression on P(malignant) -> calibrated P(malignant).
    """
    from sklearn.isotonic import IsotonicRegression

    probs = _softmax(logits)[:, 1]  # P(malignant)
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(probs, labels)
    return ir


def platt_scaling(logits, labels):
    """Platt scaling: fit logistic regression on logits."""
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    lr.fit(logits, labels)
    return lr


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------
@torch.no_grad()
def get_logits_labels(model, loader, device):
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_logits), np.concatenate(all_labels)


def eval_metrics(logits, labels, num_classes, tag=""):
    """Compute full metrics from logits and labels."""
    probs = _softmax(logits)
    preds = logits.argmax(axis=1)

    acc = (preds == labels).mean()

    # Per-class recall for balanced accuracy
    recalls = []
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() > 0:
            recalls.append((preds[mask] == c).mean())
    bal_acc = np.mean(recalls)

    # Sensitivity (malignant=1) and specificity (benign=0)
    sens = recalls[1] if len(recalls) > 1 else recalls[0]
    spec = recalls[0] if len(recalls) > 1 else 0.0

    # ROC-AUC
    pos_probs = probs[:, 1]
    thresholds = np.sort(np.unique(pos_probs))
    tpr_list, fpr_list = [1.0], [1.0]
    for t in thresholds:
        pred_pos = pos_probs >= t
        tp = ((pred_pos) & (labels == 1)).sum()
        fp = ((pred_pos) & (labels == 0)).sum()
        fn = ((~pred_pos) & (labels == 1)).sum()
        tn = ((~pred_pos) & (labels == 0)).sum()
        tpr_list.append(tp / max(tp + fn, 1))
        fpr_list.append(fp / max(fp + tn, 1))
    tpr_list.append(0.0)
    fpr_list.append(0.0)
    roc_auc = -float(np.trapezoid(tpr_list, fpr_list))

    ece = compute_ece(labels, probs, preds)
    brier = compute_brier(labels, probs, num_classes)

    # Optimal threshold (Youden's J)
    best_j, best_thresh, best_bal = -1, 0.5, bal_acc
    for t in np.arange(0.3, 0.98, 0.005):
        t_preds = (pos_probs >= t).astype(int)
        t_recalls = []
        for c in range(num_classes):
            mask = labels == c
            if mask.sum() > 0:
                t_recalls.append((t_preds[mask] == c).mean())
        t_bal = np.mean(t_recalls)
        if t_bal > best_bal:
            best_bal = t_bal
            best_thresh = t

    metrics = {
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "sensitivity": round(float(sens), 4),
        "specificity": round(float(spec), 4),
        "roc_auc": round(float(roc_auc), 4),
        "ece": round(float(ece), 4),
        "brier_score": round(float(brier), 4),
        "optimal_threshold": round(float(best_thresh), 4),
        "thresh_balanced_accuracy": round(float(best_bal), 4),
    }

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Model Soup + Calibration")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = args.device
    os.makedirs(args.output, exist_ok=True)

    # Data
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    val_tf = transforms.Compose([
        transforms.Resize(args.image_size + 32),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    val_dir = os.path.join(args.data_root, "val")
    val_ds = datasets.ImageFolder(val_dir, transform=val_tf)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)
    num_classes = len(val_ds.classes)

    print(f"Model Soup: averaging {len(args.checkpoints)} checkpoints")

    # 1. Make soup
    soup_model, class_names, num_classes = make_soup(args.checkpoints, device)

    # 2. Get logits
    print("Computing soup predictions...")
    logits, labels = get_logits_labels(soup_model, val_loader, device)

    # 3. Base metrics
    base = eval_metrics(logits, labels, num_classes, "soup")

    # 4. Temperature scaling
    best_T = temperature_scaling(logits, labels)
    ts_logits = logits / best_T
    ts_probs = _softmax(ts_logits)
    ts_preds = ts_logits.argmax(axis=1)
    ts_ece = compute_ece(labels, ts_probs, ts_preds)
    ts_brier = compute_brier(labels, ts_probs, num_classes)

    # 5. Isotonic regression
    try:
        ir = isotonic_calibration(logits, labels)
        raw_probs = _softmax(logits)[:, 1]
        ir_probs_pos = ir.predict(raw_probs)
        ir_probs = np.column_stack([1 - ir_probs_pos, ir_probs_pos])
        ir_preds = (ir_probs_pos >= 0.5).astype(int)
        ir_ece = compute_ece(labels, ir_probs, ir_preds)
        ir_brier = compute_brier(labels, ir_probs, num_classes)
        has_isotonic = True
    except ImportError:
        has_isotonic = False
        ir_ece, ir_brier = None, None

    # 6. Platt scaling
    try:
        platt = platt_scaling(logits, labels)
        platt_probs = platt.predict_proba(logits)
        platt_preds = platt.predict(logits)
        platt_ece = compute_ece(labels, platt_probs, platt_preds)
        platt_brier = compute_brier(labels, platt_probs, num_classes)
        has_platt = True
    except ImportError:
        has_platt = False
        platt_ece, platt_brier = None, None

    # Print results
    print("=" * 60)
    print(f"MODEL SOUP RESULTS (val n={len(labels)})")
    print("=" * 60)
    for k, v in base.items():
        print(f"  {k:35s}: {v}")

    print()
    print("CALIBRATION COMPARISON:")
    print(f"  {'Method':25s} {'ECE':>10s} {'Brier':>10s}")
    print(f"  {'-'*47}")
    print(f"  {'Raw':25s} {base['ece']:10.4f} {base['brier_score']:10.4f}")
    print(f"  {'Temperature (T={:.2f})'.format(best_T):25s} {ts_ece:10.4f} {ts_brier:10.4f}")
    if has_isotonic:
        print(f"  {'Isotonic regression':25s} {ir_ece:10.4f} {ir_brier:10.4f}")
    if has_platt:
        print(f"  {'Platt scaling':25s} {platt_ece:10.4f} {platt_brier:10.4f}")
    print("=" * 60)

    # Save
    results = {
        "soup": base,
        "temperature": best_T,
        "temp_scaled_ece": round(ts_ece, 4),
        "temp_scaled_brier": round(ts_brier, 4),
    }
    if has_isotonic:
        results["isotonic_ece"] = round(ir_ece, 4)
        results["isotonic_brier"] = round(ir_brier, 4)
    if has_platt:
        results["platt_ece"] = round(platt_ece, 4)
        results["platt_brier"] = round(platt_brier, 4)

    with open(os.path.join(args.output, "soup_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nOutputs saved to: {args.output}/")


if __name__ == "__main__":
    main()

"""
Ensemble evaluation: average predictions across multiple seed checkpoints.

Loads N checkpoints, averages their softmax outputs, and evaluates.
This is a "free" improvement requiring no retraining — just better inference.

Usage:
    python ensemble_eval.py \
        --checkpoints runs_phase2_jem_classic/*/best_model.pt \
        --data-root /path/to/breakhis_binary_patient \
        --output ensemble_results/jem_classic \
        --device cuda

For OOD ensemble:
    python ensemble_eval.py \
        --checkpoints runs_phase2_jem_classic/*/best_model.pt \
        --data-root /path/to/breakhis_binary_patient \
        --ood-root /path/to/NCT-CRC-HE-100K \
        --output ensemble_results/jem_classic \
        --device cuda
"""

import argparse
import json
import os
import csv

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


class FeatureHook:
    """Hook to capture penultimate layer features (before fc)."""
    def __init__(self, module):
        self.features = None
        self.hook = module.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        self.features = output.flatten(1)

    def remove(self):
        self.hook.remove()


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def load_model(ckpt_path, device):
    """Load a single checkpoint, return model + metadata."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    train_args = ckpt.get("args", {})
    class_names = ckpt.get("classes", [])
    num_classes = len(class_names)
    use_sn = train_args.get("spectral_norm", False)

    model = ResNetJEM(num_classes=num_classes, pretrained=False, use_spectral_norm=use_sn)
    if "ema" in ckpt:
        model.load_state_dict(ckpt["ema"], strict=True)
    else:
        model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()
    return model, class_names, num_classes, use_sn


@torch.no_grad()
def get_ensemble_outputs(models_list, loader, device, hooks=None):
    """Average logits across all models in the ensemble."""
    all_logits_sum = []
    all_labels = []
    all_features_list = [[] for _ in models_list]  # per-model features

    for x, y in loader:
        x = x.to(device)
        batch_logits = torch.zeros(x.size(0), models_list[0](x).size(1), device=device)

        for i, model in enumerate(models_list):
            logits = model(x)
            batch_logits += logits
            if hooks and hooks[i] is not None:
                all_features_list[i].append(hooks[i].features.cpu())

        batch_logits /= len(models_list)
        all_logits_sum.append(batch_logits.cpu())
        all_labels.append(y)

    all_logits = torch.cat(all_logits_sum).numpy()
    all_labels = torch.cat(all_labels).numpy()

    # Softmax from averaged logits
    shifted = all_logits - all_logits.max(axis=1, keepdims=True)
    all_probs = np.exp(shifted)
    all_probs = all_probs / all_probs.sum(axis=1, keepdims=True)
    all_preds = all_logits.argmax(axis=1)
    all_energies = -np.log(np.exp(all_logits).sum(axis=1))

    # Concatenate features per model
    all_features = None
    if hooks:
        feats_per_model = []
        for feat_list in all_features_list:
            if feat_list:
                feats_per_model.append(torch.cat(feat_list).numpy())
        if feats_per_model:
            # Average features across models
            all_features = np.mean(feats_per_model, axis=0)

    return all_logits, all_labels, all_preds, all_probs, all_energies, all_features


def compute_binary_metrics(labels, preds, pos_probs, pos_label=1):
    n = len(labels)
    tp = int(((preds == pos_label) & (labels == pos_label)).sum())
    tn = int(((preds != pos_label) & (labels != pos_label)).sum())
    fp = int(((preds == pos_label) & (labels != pos_label)).sum())
    fn = int(((preds != pos_label) & (labels == pos_label)).sum())

    accuracy = (tp + tn) / n
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    precision_val = tp / max(tp + fp, 1)
    recall = sensitivity
    f1 = 2 * precision_val * recall / max(precision_val + recall, 1e-8)
    balanced_acc = (sensitivity + specificity) / 2.0

    # ROC-AUC and PR-AUC via sklearn (tie-aware)
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = (labels == pos_label).astype(int)
    roc_auc = float(roc_auc_score(y, pos_probs)) if len(np.unique(y)) > 1 else float("nan")
    pr_auc = float(average_precision_score(y, pos_probs)) if len(np.unique(y)) > 1 else float("nan")

    return {
        "accuracy": accuracy, "balanced_accuracy": balanced_acc,
        "sensitivity": sensitivity, "specificity": specificity,
        "precision": precision_val, "recall": recall, "f1_macro": f1,
        "roc_auc": roc_auc, "pr_auc": pr_auc,
    }


def compute_multiclass_metrics(labels, preds, probs, num_classes):
    """Compute classification metrics for multiclass (>2 classes)."""
    n = len(labels)
    accuracy = float((preds == labels).sum()) / n

    # Per-class metrics
    per_class = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for c in range(num_classes):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        support = int((labels == c).sum())

        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1_c = 2 * prec * rec / max(prec + rec, 1e-8)

        per_class[str(c)] = {
            "precision": prec, "recall": rec, "f1": f1_c, "support": support,
        }
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1_c)
        supports.append(support)

    precisions = np.array(precisions)
    recalls = np.array(recalls)
    f1s = np.array(f1s)
    supports = np.array(supports, dtype=float)

    macro_precision = float(precisions.mean())
    macro_recall = float(recalls.mean())
    macro_f1 = float(f1s.mean())
    weighted_f1 = float((f1s * supports).sum() / max(supports.sum(), 1))

    # Balanced accuracy = macro recall
    balanced_accuracy = float(recalls.mean())

    # Cohen's kappa
    p_o = accuracy
    p_e = 0.0
    for c in range(num_classes):
        p_pred = float((preds == c).sum()) / n
        p_true = float((labels == c).sum()) / n
        p_e += p_pred * p_true
    cohens_kappa = (p_o - p_e) / max(1.0 - p_e, 1e-8)

    # One-vs-rest macro ROC-AUC
    class_aucs = []
    for c in range(num_classes):
        y_bin = (labels == c).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == n:
            continue  # skip degenerate classes
        scores_c = probs[:, c]
        desc_idx = np.argsort(-scores_c)
        y_sorted = y_bin[desc_idx]
        tps = np.cumsum(y_sorted)
        fps = np.cumsum(1 - y_sorted)
        tpr = np.concatenate([[0], tps / max(tps[-1], 1)])
        fpr = np.concatenate([[0], fps / max(fps[-1], 1)])
        class_aucs.append(float(np.trapz(tpr, fpr)))
    roc_auc_macro = float(np.mean(class_aucs)) if class_aucs else 0.0

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "cohens_kappa": cohens_kappa,
        "roc_auc_macro": roc_auc_macro,
        "per_class": per_class,
    }


def compute_ece(labels, probs, preds, n_bins=15):
    confidences = probs[np.arange(len(preds)), preds]
    correct = (preds == labels).astype(float)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        n_in_bin = mask.sum()
        if n_in_bin == 0:
            continue
        avg_conf = float(confidences[mask].mean())
        avg_acc = float(correct[mask].mean())
        ece += abs(avg_conf - avg_acc) * (n_in_bin / len(labels))
    return float(ece)


def compute_brier(labels, probs, num_classes):
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def find_optimal_threshold(labels, pos_probs, pos_label=1):
    y = (labels == pos_label).astype(int)
    thresholds = np.linspace(0.01, 0.99, 199)
    best_j, best_t, best_m = -1.0, 0.5, {}
    for t in thresholds:
        preds_t = (pos_probs >= t).astype(int)
        tp = int(((preds_t == 1) & (y == 1)).sum())
        tn = int(((preds_t == 0) & (y == 0)).sum())
        fp = int(((preds_t == 1) & (y == 0)).sum())
        fn = int(((preds_t == 0) & (y == 1)).sum())
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        j = sens + spec - 1.0
        if j > best_j:
            best_j = j
            best_t = float(t)
            best_m = {"balanced_accuracy": (sens + spec) / 2.0,
                       "sensitivity": sens, "specificity": spec}
    return best_t, best_m


def knn_ood_scores(train_feats, test_feats, k=50):
    """KNN OOD scoring: distance to k-th nearest neighbor in training set."""
    # Normalize
    train_norm = train_feats / (np.linalg.norm(train_feats, axis=1, keepdims=True) + 1e-8)
    test_norm = test_feats / (np.linalg.norm(test_feats, axis=1, keepdims=True) + 1e-8)

    scores = []
    batch_size = 256
    for i in range(0, len(test_norm), batch_size):
        batch = test_norm[i:i + batch_size]
        # Cosine similarity -> distance
        sims = batch @ train_norm.T  # (batch, n_train)
        # k-th largest similarity = k-th nearest neighbor
        topk = np.partition(sims, -k, axis=1)[:, -k]
        # Distance = 1 - similarity (higher = more OOD)
        scores.append(1.0 - topk)

    return np.concatenate(scores)


def ood_auroc(id_scores, ood_scores):
    """AUROC for OOD detection. Higher score = more OOD."""
    labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])
    desc_idx = np.argsort(-scores)
    y_sorted = labels[desc_idx]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    tpr = np.concatenate([[0], tps / max(tps[-1], 1)])
    fpr = np.concatenate([[0], fps / max(fps[-1], 1)])
    return float(np.trapz(tpr, fpr))


def ood_fpr_at_tpr(id_scores, ood_scores, target_tpr=0.95):
    """FPR at target TPR for OOD detection."""
    labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])
    desc_idx = np.argsort(-scores)
    y_sorted = labels[desc_idx]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    tpr = tps / max(tps[-1], 1)
    fpr = fps / max(fps[-1], 1)

    # Find first index where TPR >= target
    idx = np.searchsorted(tpr, target_tpr)
    if idx >= len(fpr):
        return 1.0
    return float(fpr[idx])


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Ensemble evaluation across seed checkpoints")
    parser.add_argument("--checkpoints", nargs="+", required=True,
                        help="Paths to best_model.pt files")
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--ood-root", type=str, default=None,
                        help="OOD dataset root (e.g., NCT-CRC-HE-100K)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", type=str, default="ensemble_results")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    # Load all models
    print(f"Loading {len(args.checkpoints)} checkpoints...")
    models_list = []
    class_names = None
    num_classes = None
    hooks = []

    for ckpt_path in args.checkpoints:
        model, cn, nc, use_sn = load_model(ckpt_path, device)
        models_list.append(model)
        if class_names is None:
            class_names, num_classes = cn, nc
        # Attach feature hook for KNN OOD
        hook = FeatureHook(model.backbone.avgpool)
        hooks.append(hook)
        print(f"  Loaded: {ckpt_path}")

    print(f"\nEnsemble of {len(models_list)} models")
    print(f"  Classes: {class_names}")

    # Data
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    val_dir = os.path.join(args.data_root, "val")
    val_ds = datasets.ImageFolder(val_dir, transform=val_tf)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    print(f"  Val: {len(val_ds)} images")

    # Ensemble evaluation on val set
    print("\nComputing ensemble predictions on val set...")
    logits, labels, preds, probs, energies, val_features = get_ensemble_outputs(
        models_list, val_loader, device, hooks)

    # Metrics
    metrics = {}

    if num_classes == 2:
        pos_label = class_names.index("malignant") if "malignant" in class_names else 1
        pos_probs = probs[:, pos_label]

        cls_metrics = compute_binary_metrics(labels, preds, pos_probs, pos_label)
        metrics.update(cls_metrics)

        # Threshold optimization (Youden's J -- binary only)
        best_thresh, thresh_m = find_optimal_threshold(labels, pos_probs, pos_label)
        metrics["optimal_threshold"] = best_thresh
        for k, v in thresh_m.items():
            metrics[f"thresh_{k}"] = v
    else:
        cls_metrics = compute_multiclass_metrics(labels, preds, probs, num_classes)
        # Store per_class separately so top-level stays flat for JSON
        per_class = cls_metrics.pop("per_class")
        metrics.update(cls_metrics)
        metrics["per_class"] = per_class

    ece = compute_ece(labels, probs, preds)
    brier = compute_brier(labels, probs, num_classes)
    metrics["ece"] = ece
    metrics["brier_score"] = brier
    metrics["mean_energy"] = float(energies.mean())

    # Output
    out_dir = args.output
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"ENSEMBLE RESULTS ({len(models_list)} models, val n={len(labels)})")
    print(f"{'='*60}")
    if num_classes == 2:
        summary_keys = [
            "accuracy", "balanced_accuracy", "sensitivity", "specificity",
            "precision", "f1_macro", "roc_auc", "pr_auc", "ece", "brier_score",
            "mean_energy", "optimal_threshold",
            "thresh_balanced_accuracy", "thresh_sensitivity", "thresh_specificity",
        ]
    else:
        summary_keys = [
            "accuracy", "balanced_accuracy",
            "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
            "cohens_kappa", "roc_auc_macro",
            "ece", "brier_score", "mean_energy",
        ]
    for k in summary_keys:
        if k in metrics:
            print(f"  {k:30s}: {metrics[k]:.4f}")
    if num_classes > 2 and "per_class" in metrics:
        print(f"  {'---per-class---':^30s}")
        for c in sorted(metrics["per_class"].keys(), key=int):
            pc = metrics["per_class"][c]
            name = class_names[int(c)] if int(c) < len(class_names) else c
            print(f"  {name:30s}: F1={pc['f1']:.4f}  P={pc['precision']:.4f}"
                  f"  R={pc['recall']:.4f}  n={pc['support']}")
    print(f"{'='*60}")

    # OOD evaluation if requested
    if args.ood_root:
        print(f"\nRunning ensemble OOD detection...")

        # Get training features for KNN
        train_dir = os.path.join(args.data_root, "train")
        train_ds = datasets.ImageFolder(train_dir, transform=val_tf)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

        print(f"  Extracting training features ({len(train_ds)} images)...")
        _, _, _, _, _, train_features = get_ensemble_outputs(
            models_list, train_loader, device, hooks)

        # OOD data
        ood_ds = datasets.ImageFolder(args.ood_root, transform=val_tf)
        ood_loader = DataLoader(ood_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
        print(f"  OOD: {len(ood_ds)} images ({args.ood_root})")

        print(f"  Computing OOD scores...")
        ood_logits, _, _, ood_probs, ood_energies, ood_features = get_ensemble_outputs(
            models_list, ood_loader, device, hooks)

        # Energy OOD
        energy_auroc = ood_auroc(energies, ood_energies)
        energy_fpr = ood_fpr_at_tpr(energies, ood_energies)

        # Softmax OOD (max prob)
        id_max_prob = 1.0 - probs.max(axis=1)
        ood_max_prob = 1.0 - ood_probs.max(axis=1)
        softmax_auroc = ood_auroc(id_max_prob, ood_max_prob)
        softmax_fpr = ood_fpr_at_tpr(id_max_prob, ood_max_prob)

        # KNN OOD
        print(f"  Computing ensemble KNN scores (k=50)...")
        id_knn = knn_ood_scores(train_features, val_features, k=50)
        ood_knn = knn_ood_scores(train_features, ood_features, k=50)
        knn_auroc = ood_auroc(id_knn, ood_knn)
        knn_fpr = ood_fpr_at_tpr(id_knn, ood_knn)

        metrics["ood_energy_auroc"] = energy_auroc
        metrics["ood_energy_fpr95"] = energy_fpr
        metrics["ood_softmax_auroc"] = softmax_auroc
        metrics["ood_softmax_fpr95"] = softmax_fpr
        metrics["ood_knn_auroc"] = knn_auroc
        metrics["ood_knn_fpr95"] = knn_fpr

        print(f"\n{'='*60}")
        print(f"ENSEMBLE OOD RESULTS")
        print(f"{'='*60}")
        print(f"  {'Method':30s} {'AUROC':>8s} {'FPR@95':>8s}")
        print(f"  {'-'*48}")
        print(f"  {'Energy':30s} {energy_auroc:8.4f} {energy_fpr:8.4f}")
        print(f"  {'Softmax':30s} {softmax_auroc:8.4f} {softmax_fpr:8.4f}")
        print(f"  {'KNN (k=50)':30s} {knn_auroc:8.4f} {knn_fpr:8.4f}")
        print(f"{'='*60}")

    # Clean up hooks
    for h in hooks:
        h.remove()

    # Save
    metrics["n_models"] = len(models_list)
    metrics["checkpoints"] = args.checkpoints

    with open(os.path.join(out_dir, "ensemble_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nOutputs saved to: {out_dir}/")


if __name__ == "__main__":
    main()

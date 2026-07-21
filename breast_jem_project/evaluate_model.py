"""
Post-training evaluation for JEM / baseline models.

Loads a best_model.pt checkpoint, runs full evaluation on the validation set,
and produces research-grade outputs:

  metrics.json          — all scalar metrics
  predictions.csv       — per-sample: path, true label, predicted label, probabilities, energy
  confusion_matrix.csv  — N x N confusion matrix
  roc_data.csv          — FPR/TPR pairs for ROC curve
  pr_data.csv           — precision/recall pairs for PR curve
  calibration_data.csv  — bin-level calibration data for reliability diagram
  plots/                — confusion matrix, ROC, PR, reliability diagram, energy histogram

Metrics computed:
  Classification: accuracy, balanced accuracy, sensitivity, specificity,
                  precision, recall, F1 (macro), ROC-AUC, PR-AUC
  Calibration:    ECE (15 bins), Brier score
  Energy:         mean energy (in-dist), per-class energy

Every metric is justified:
  - Sensitivity (malignant recall): missing cancer is the critical failure mode
  - Specificity (benign recall): unnecessary treatment cost
  - ROC-AUC: threshold-independent discrimination measure
  - PR-AUC: more informative than ROC under class imbalance
  - ECE: standard calibration metric (Guo et al., 2017)
  - Brier score: proper scoring rule combining calibration + discrimination
  - Energy scores: JEM-specific — validates that the energy model learns a
    meaningful density over inputs
"""

import argparse
import csv
import json
import os
from pathlib import Path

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
    def __init__(self, num_classes: int, pretrained: bool = False,
                 use_spectral_norm: bool = False, aux_energy_head: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_feats, num_classes)
        self.aux_energy_head = aux_energy_head

        if aux_energy_head:
            self.energy_head = nn.Sequential(
                nn.Linear(in_feats, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 1),
            )
            if use_spectral_norm:
                for module in self.energy_head.modules():
                    if isinstance(module, nn.Linear):
                        try:
                            nn.utils.spectral_norm(module)
                        except Exception:
                            pass

        if use_spectral_norm:
            apply_spectral_norm(self.backbone)

    def forward(self, x):
        return self.backbone(x)


# ------------------------------------------------------------------
# Metric computation (pure numpy, no sklearn dependency)
# ------------------------------------------------------------------
def compute_binary_metrics(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray,
                           pos_label: int = 1):
    """Compute full binary classification metrics.

    Args:
        labels: true labels (0 or 1), shape (N,)
        preds: predicted labels, shape (N,)
        probs: predicted probability for the POSITIVE class, shape (N,)
        pos_label: which class index is the positive (malignant) class
    """
    n = len(labels)
    tp = int(((preds == pos_label) & (labels == pos_label)).sum())
    tn = int(((preds != pos_label) & (labels != pos_label)).sum())
    fp = int(((preds == pos_label) & (labels != pos_label)).sum())
    fn = int(((preds != pos_label) & (labels == pos_label)).sum())

    accuracy = (tp + tn) / n
    sensitivity = tp / max(tp + fn, 1)      # recall for malignant
    specificity = tn / max(tn + fp, 1)      # recall for benign
    precision = tp / max(tp + fp, 1)
    recall = sensitivity
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    balanced_acc = (sensitivity + specificity) / 2.0

    # ROC-AUC (trapezoidal)
    roc_auc, fpr_list, tpr_list = _compute_roc_auc(labels, probs, pos_label)

    # PR-AUC (trapezoidal)
    pr_auc, prec_list, rec_list = _compute_pr_auc(labels, probs, pos_label)

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "recall": recall,
        "f1_macro": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }, fpr_list, tpr_list, prec_list, rec_list


def _compute_roc_auc(labels, scores, pos_label):
    """ROC-AUC via sklearn (tie-aware). Returns (auc, fpr_curve, tpr_curve)."""
    from sklearn.metrics import roc_auc_score, roc_curve
    y = (labels == pos_label).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan"), [0.0, 1.0], [0.0, 1.0]
    auc = float(roc_auc_score(y, scores))
    fpr, tpr, _ = roc_curve(y, scores)
    return auc, fpr.tolist(), tpr.tolist()


def _compute_pr_auc(labels, scores, pos_label):
    """PR-AUC via sklearn. Returns (auc, precision_curve, recall_curve)."""
    from sklearn.metrics import average_precision_score, precision_recall_curve
    y = (labels == pos_label).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan"), [1.0, 1.0], [0.0, 1.0]
    auc = float(average_precision_score(y, scores))
    precision, recall, _ = precision_recall_curve(y, scores)
    return auc, precision.tolist(), recall.tolist()


def compute_multiclass_metrics(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray,
                                num_classes: int):
    """Compute per-class and macro/weighted metrics for multiclass.

    Returns all metrics needed for a publishable thesis:
      - accuracy, balanced_accuracy (macro recall)
      - macro and weighted precision/recall/F1
      - Cohen's kappa, top-2 accuracy
      - One-vs-rest ROC-AUC (macro + per-class)
      - Per-class precision/recall/F1/support/AUC
    """
    n = len(labels)
    accuracy = float((preds == labels).sum()) / n

    per_class = {}
    recalls = []
    precisions = []
    f1s = []
    supports = []

    for c in range(num_classes):
        tp = int(((preds == c) & (labels == c)).sum())
        fp = int(((preds == c) & (labels != c)).sum())
        fn = int(((preds != c) & (labels == c)).sum())
        support = int((labels == c).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        per_class[c] = {"precision": prec, "recall": rec, "f1": f1,
                        "tp": tp, "fp": fp, "fn": fn, "support": support}
        recalls.append(rec)
        precisions.append(prec)
        f1s.append(f1)
        supports.append(support)

    balanced_acc = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))
    macro_prec = float(np.mean(precisions))
    macro_rec = float(np.mean(recalls))

    # Weighted metrics (weight by class support — important for imbalanced data)
    total = sum(supports)
    weighted_f1 = sum(f1s[c] * supports[c] for c in range(num_classes)) / max(total, 1)
    weighted_prec = sum(precisions[c] * supports[c] for c in range(num_classes)) / max(total, 1)
    weighted_rec = sum(recalls[c] * supports[c] for c in range(num_classes)) / max(total, 1)

    # Cohen's kappa: (p_o - p_e) / (1 - p_e)
    p_o = accuracy
    p_e = sum((supports[c] / max(total, 1)) * (int((preds == c).sum()) / max(total, 1))
              for c in range(num_classes))
    cohens_kappa = float((p_o - p_e) / max(1 - p_e, 1e-8)) if p_e < 1.0 else 0.0

    # Top-2 accuracy (common for fine-grained classification)
    top2_indices = np.argsort(probs, axis=1)[:, -2:]
    top2_correct = sum(1 for i in range(n) if labels[i] in top2_indices[i])
    top2_accuracy = float(top2_correct) / n

    # One-vs-rest ROC-AUC (macro average + per-class)
    roc_aucs = []
    per_class_auc = {}
    for c in range(num_classes):
        binary_labels = (labels == c).astype(int)
        class_probs = probs[:, c]
        if binary_labels.sum() == 0 or binary_labels.sum() == len(binary_labels):
            continue
        auc_c, _, _ = _compute_roc_auc(binary_labels, class_probs, pos_label=1)
        roc_aucs.append(auc_c)
        per_class_auc[c] = auc_c
    roc_auc = float(np.mean(roc_aucs)) if roc_aucs else 0.0

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "weighted_precision": weighted_prec,
        "weighted_recall": weighted_rec,
        "cohens_kappa": cohens_kappa,
        "top2_accuracy": top2_accuracy,
        "roc_auc": roc_auc,
        "per_class": per_class,
        "per_class_auc": per_class_auc,
    }


# ------------------------------------------------------------------
# Calibration
# ------------------------------------------------------------------
def compute_ece(labels: np.ndarray, probs: np.ndarray, preds: np.ndarray, n_bins: int = 15):
    """Expected Calibration Error (Guo et al., 2017).

    For each bin of predicted confidence: |avg_confidence - avg_accuracy|
    weighted by fraction of samples in that bin.
    """
    confidences = probs[np.arange(len(preds)), preds]
    correct = (preds == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_data = []

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)

        n_in_bin = mask.sum()
        if n_in_bin == 0:
            bin_data.append({"bin_lo": lo, "bin_hi": hi, "count": 0,
                             "avg_confidence": 0, "avg_accuracy": 0, "gap": 0})
            continue

        avg_conf = float(confidences[mask].mean())
        avg_acc = float(correct[mask].mean())
        gap = abs(avg_conf - avg_acc)
        ece += gap * (n_in_bin / len(labels))
        bin_data.append({"bin_lo": lo, "bin_hi": hi, "count": int(n_in_bin),
                         "avg_confidence": avg_conf, "avg_accuracy": avg_acc, "gap": gap})

    return float(ece), bin_data


def compute_brier_score(labels: np.ndarray, probs: np.ndarray, num_classes: int):
    """Brier score: mean squared error between predicted probs and one-hot labels.
    Lower is better. Proper scoring rule that captures both calibration and discrimination."""
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(((probs - one_hot) ** 2).sum(axis=1).mean())


def find_optimal_threshold(labels: np.ndarray, pos_probs: np.ndarray, pos_label: int = 1):
    """Find optimal classification threshold using Youden's J statistic on ROC curve.

    Instead of the default 0.5 threshold, finds the threshold that maximizes
    sensitivity + specificity - 1. This is standard practice for imbalanced
    binary classification (Youden, 1950).

    Returns: (best_threshold, metrics_at_threshold)
    """
    y = (labels == pos_label).astype(int)
    thresholds = np.linspace(0.01, 0.99, 199)

    best_j = -1.0
    best_t = 0.5
    best_metrics = {}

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
            prec = tp / max(tp + fp, 1)
            acc = (tp + tn) / len(y)
            f1 = 2 * prec * sens / max(prec + sens, 1e-8)
            best_metrics = {
                "accuracy": acc,
                "balanced_accuracy": (sens + spec) / 2.0,
                "sensitivity": sens,
                "specificity": spec,
                "precision": prec,
                "f1_macro": f1,
                "youden_j": float(best_j),
            }

    return best_t, best_metrics


@torch.no_grad()
def run_tta(model, loader, device, n_augs=6):
    """Test-Time Augmentation: average predictions over augmented views.

    For histopathology, tissue orientation is arbitrary, so flips and 90-degree
    rotations are semantically valid augmentations (Tellez et al., 2019).

    Augmentations: original, hflip, vflip, hflip+vflip, rot90, rot270
    """
    from torchvision import transforms as T

    model.eval()
    all_logits_sum = []
    all_labels = []

    for x, y in loader:
        x = x.to(device)
        batch_logits = model(x)

        # Horizontal flip
        batch_logits = batch_logits + model(torch.flip(x, dims=[3]))
        # Vertical flip
        batch_logits = batch_logits + model(torch.flip(x, dims=[2]))
        # Both flips
        batch_logits = batch_logits + model(torch.flip(x, dims=[2, 3]))
        # Rot90
        batch_logits = batch_logits + model(torch.rot90(x, k=1, dims=[2, 3]))
        # Rot270
        batch_logits = batch_logits + model(torch.rot90(x, k=3, dims=[2, 3]))

        batch_logits = batch_logits / 6.0  # average over 6 views

        all_logits_sum.append(batch_logits.cpu())
        all_labels.append(y)

    all_logits = torch.cat(all_logits_sum).numpy()
    all_labels = torch.cat(all_labels).numpy()

    # Softmax probabilities from averaged logits
    all_probs = np.exp(all_logits - all_logits.max(axis=1, keepdims=True))
    all_probs = all_probs / all_probs.sum(axis=1, keepdims=True)
    all_preds = all_logits.argmax(axis=1)
    all_energies = -np.log(np.exp(all_logits).sum(axis=1))

    return all_logits, all_labels, all_preds, all_probs, all_energies


def fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray, num_classes: int):
    """Temperature scaling (Guo et al., 2017).

    Learns a single scalar T > 0 that minimizes NLL on the provided data.
    This is the standard post-hoc calibration method. We use it as a baseline
    to show whether JEM's calibration advantage is "free" (achievable by any
    model with temp scaling) or genuine.

    Uses simple grid search — no autograd dependency needed.
    """
    best_T = 1.0
    best_nll = float("inf")

    for T in np.concatenate([np.arange(0.1, 3.0, 0.05), np.arange(3.0, 10.0, 0.5)]):
        scaled = logits / T
        # Numerically stable softmax
        shifted = scaled - scaled.max(axis=1, keepdims=True)
        exp_shifted = np.exp(shifted)
        log_probs = shifted - np.log(exp_shifted.sum(axis=1, keepdims=True))
        nll = -log_probs[np.arange(len(labels)), labels].mean()

        if nll < best_nll:
            best_nll = nll
            best_T = T

    # Compute calibration metrics at best temperature
    scaled = logits / best_T
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    ts_probs = np.exp(shifted)
    ts_probs = ts_probs / ts_probs.sum(axis=1, keepdims=True)
    ts_preds = scaled.argmax(axis=1)

    ts_ece, _ = compute_ece(labels, ts_probs, ts_preds, n_bins=15)
    ts_brier = compute_brier_score(labels, ts_probs, num_classes)

    return float(best_T), ts_ece, ts_brier


# ------------------------------------------------------------------
# Plotting (matplotlib optional — degrades gracefully)
# ------------------------------------------------------------------
def _try_plot(plot_dir: str, name: str, plot_fn):
    """Try to create a plot; skip silently if matplotlib not available."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 1, figsize=(6, 5))
        plot_fn(fig, ax)
        path = os.path.join(plot_dir, name)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved {path}")
    except ImportError:
        print(f"  [skip plot] matplotlib not installed — {name}")


def plot_confusion_matrix(cm: np.ndarray, class_names: list, plot_dir: str):
    def _plot(fig, ax):
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)),
               xticklabels=class_names, yticklabels=class_names,
               xlabel="Predicted", ylabel="True", title="Confusion Matrix")
        if len(class_names) > 4:
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(45)
                lbl.set_ha("right")
                lbl.set_fontsize(7)
            for lbl in ax.get_yticklabels():
                lbl.set_fontsize(7)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black",
                        fontsize=7 if len(class_names) > 4 else 10)
    _try_plot(plot_dir, "confusion_matrix.png", _plot)


def plot_confusion_matrix_normalized(cm: np.ndarray, class_names: list, plot_dir: str):
    """Row-normalized confusion matrix (shows per-class recall patterns)."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = cm.astype(float) / np.maximum(row_sums, 1)
    def _plot(fig, ax):
        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax)
        ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)),
               xticklabels=class_names, yticklabels=class_names,
               xlabel="Predicted", ylabel="True", title="Normalized Confusion Matrix (Recall)")
        if len(class_names) > 4:
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(45)
                lbl.set_ha("right")
                lbl.set_fontsize(7)
            for lbl in ax.get_yticklabels():
                lbl.set_fontsize(7)
        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm_norm[i, j] > 0.5 else "black",
                        fontsize=6 if len(class_names) > 4 else 9)
    _try_plot(plot_dir, "confusion_matrix_normalized.png", _plot)


def plot_multiclass_roc(labels, probs, num_classes, class_names, plot_dir):
    """One-vs-rest ROC curves for each class + macro average."""
    def _plot(fig, ax):
        macro_auc_sum = 0.0
        n_valid = 0
        for c in range(num_classes):
            binary_labels = (labels == c).astype(int)
            class_probs = probs[:, c]
            if binary_labels.sum() == 0 or binary_labels.sum() == len(binary_labels):
                continue
            auc_c, fpr, tpr = _compute_roc_auc(binary_labels, class_probs, pos_label=1)
            short_name = class_names[c][:12]
            ax.plot(fpr, tpr, lw=1.2, label=f"{short_name} ({auc_c:.3f})")
            macro_auc_sum += auc_c
            n_valid += 1
        macro_auc = macro_auc_sum / max(n_valid, 1)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
               title=f"One-vs-Rest ROC (macro AUC={macro_auc:.3f})",
               xlim=[0, 1], ylim=[0, 1.02])
        ax.legend(fontsize=6, loc="lower right")
    _try_plot(plot_dir, "roc_multiclass.png", _plot)


def plot_roc(fpr, tpr, auc_val, plot_dir):
    def _plot(fig, ax):
        ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC={auc_val:.4f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
               title="ROC Curve", xlim=[0, 1], ylim=[0, 1.02])
        ax.legend(loc="lower right")
    _try_plot(plot_dir, "roc_curve.png", _plot)


def plot_pr(prec_list, rec_list, auc_val, plot_dir):
    def _plot(fig, ax):
        ax.plot(rec_list, prec_list, lw=2, label=f"PR (AUC={auc_val:.4f})")
        ax.set(xlabel="Recall", ylabel="Precision",
               title="Precision-Recall Curve", xlim=[0, 1], ylim=[0, 1.02])
        ax.legend(loc="lower left")
    _try_plot(plot_dir, "pr_curve.png", _plot)


def plot_reliability_diagram(bin_data, ece_val, plot_dir, filename="reliability_diagram.png"):
    def _plot(fig, ax):
        confs = [b["avg_confidence"] for b in bin_data if b["count"] > 0]
        accs = [b["avg_accuracy"] for b in bin_data if b["count"] > 0]
        ax.bar(confs, accs, width=1.0 / len(bin_data), alpha=0.6, edgecolor="black", label="Model")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
        ax.set(xlabel="Mean Predicted Confidence", ylabel="Fraction of Positives",
               title=f"Reliability Diagram (ECE={ece_val:.4f})", xlim=[0, 1], ylim=[0, 1])
        ax.legend()
    _try_plot(plot_dir, filename, _plot)


def plot_energy_histogram(energies, labels, class_names, plot_dir):
    def _plot(fig, ax):
        for c, name in enumerate(class_names):
            mask = labels == c
            if mask.sum() > 0:
                ax.hist(energies[mask], bins=50, alpha=0.5, label=name, density=True)
        ax.set(xlabel="Energy E(x) = -logsumexp(f(x))", ylabel="Density",
               title="Energy Distribution by Class")
        ax.legend()
    _try_plot(plot_dir, "energy_histogram.png", _plot)


# ------------------------------------------------------------------
# Main evaluation
# ------------------------------------------------------------------
@torch.no_grad()
def run_evaluation(model, loader, device, class_names, file_paths=None):
    """Run full evaluation, return all raw arrays."""
    model.eval()
    num_classes = len(class_names)

    all_logits = []
    all_labels = []
    all_energies = []

    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        energy = -torch.logsumexp(logits, dim=1)

        all_logits.append(logits.cpu())
        all_labels.append(y)
        all_energies.append(energy.cpu())

    all_logits = torch.cat(all_logits).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_energies = torch.cat(all_energies).numpy()

    # Softmax probabilities
    all_probs = np.exp(all_logits - all_logits.max(axis=1, keepdims=True))
    all_probs = all_probs / all_probs.sum(axis=1, keepdims=True)

    all_preds = all_logits.argmax(axis=1)

    return all_logits, all_labels, all_preds, all_probs, all_energies


def main():
    parser = argparse.ArgumentParser(description="Post-training evaluation for JEM models")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--data-root", type=str, required=True, help="Root folder containing train/ and val/")
    parser.add_argument("--split", type=str, default="val", choices=["val", "train"],
                        help="Which split to evaluate on")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory. Defaults to checkpoint's parent directory.")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Device: {device}")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = ckpt.get("args", {})
    class_names = ckpt.get("classes", [])
    num_classes = len(class_names)

    print(f"Loaded checkpoint: {args.checkpoint}")
    print(f"  Trained epoch: {ckpt.get('epoch', '?')}")
    print(f"  Classes: {class_names}")
    print(f"  Num classes: {num_classes}")

    # Reconstruct model
    use_sn = train_args.get("spectral_norm", False)
    model = ResNetJEM(num_classes=num_classes, pretrained=False, use_spectral_norm=use_sn)

    # Load weights — try EMA first if available
    if "ema" in ckpt:
        model.load_state_dict(ckpt["ema"], strict=True)
        print("  Loaded EMA weights")
    else:
        model.load_state_dict(ckpt["model"], strict=True)
        print("  Loaded model weights")
    model.to(device)
    model.eval()

    # Data
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    image_size = train_args.get("image_size", 224)

    val_tf = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    data_dir = os.path.join(args.data_root, args.split)
    ds = datasets.ImageFolder(data_dir, transform=val_tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    print(f"  Evaluating on {args.split}: {len(ds)} images, {num_classes} classes")

    # Output directory
    out_dir = args.output_dir or os.path.dirname(args.checkpoint)
    eval_dir = os.path.join(out_dir, f"eval_{args.split}")
    plot_dir = os.path.join(eval_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    # Run inference
    all_logits, all_labels, all_preds, all_probs, all_energies = run_evaluation(
        model, loader, device, class_names
    )

    # ---- Compute metrics ----
    metrics = {}

    if num_classes == 2:
        # Binary: class 1 is assumed malignant (positive)
        pos_label = class_names.index("malignant") if "malignant" in class_names else 1
        pos_probs = all_probs[:, pos_label]

        binary_metrics, fpr_list, tpr_list, prec_list, rec_list = compute_binary_metrics(
            all_labels, all_preds, pos_probs, pos_label=pos_label
        )
        metrics.update(binary_metrics)

        # Save ROC data
        with open(os.path.join(eval_dir, "roc_data.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["fpr", "tpr"])
            for fp, tp in zip(fpr_list, tpr_list):
                w.writerow([fp, tp])

        # Save PR data
        with open(os.path.join(eval_dir, "pr_data.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["recall", "precision"])
            for r, p in zip(rec_list, prec_list):
                w.writerow([r, p])

        # Plots
        plot_roc(fpr_list, tpr_list, metrics["roc_auc"], plot_dir)
        plot_pr(prec_list, rec_list, metrics["pr_auc"], plot_dir)
    else:
        multi_metrics = compute_multiclass_metrics(all_labels, all_preds, all_probs, num_classes)
        metrics.update(multi_metrics)

        # Save per-class ROC data for multiclass
        for c in range(num_classes):
            binary_labels = (all_labels == c).astype(int)
            class_probs = all_probs[:, c]
            if binary_labels.sum() == 0 or binary_labels.sum() == len(binary_labels):
                continue
            _, fpr_c, tpr_c = _compute_roc_auc(binary_labels, class_probs, pos_label=1)
            with open(os.path.join(eval_dir, f"roc_data_{class_names[c]}.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["fpr", "tpr"])
                for fp, tp in zip(fpr_c, tpr_c):
                    w.writerow([fp, tp])

        # Multiclass plots
        plot_multiclass_roc(all_labels, all_probs, num_classes, class_names, plot_dir)

    # Calibration (before temperature scaling)
    ece, bin_data = compute_ece(all_labels, all_probs, all_preds, n_bins=15)
    brier = compute_brier_score(all_labels, all_probs, num_classes)
    metrics["ece"] = ece
    metrics["brier_score"] = brier

    # Save calibration data
    with open(os.path.join(eval_dir, "calibration_data.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bin_lo", "bin_hi", "count", "avg_confidence", "avg_accuracy", "gap"])
        w.writeheader()
        w.writerows(bin_data)
    plot_reliability_diagram(bin_data, ece, plot_dir)

    # Temperature scaling baseline (Guo et al., 2017)
    # Learns a single scalar T that minimizes NLL on the val set.
    # This is the standard post-hoc calibration baseline.
    # If JEM's ECE is still lower than baseline+temp_scaling, that's a strong claim.
    best_T, ts_ece, ts_brier = fit_temperature_scaling(all_logits, all_labels, num_classes)
    metrics["temperature"] = best_T
    metrics["ece_after_tempscaling"] = ts_ece
    metrics["brier_after_tempscaling"] = ts_brier

    # Calibration plot for temp-scaled version
    ts_logits = all_logits / best_T
    ts_probs = np.exp(ts_logits - ts_logits.max(axis=1, keepdims=True))
    ts_probs = ts_probs / ts_probs.sum(axis=1, keepdims=True)
    ts_preds = ts_logits.argmax(axis=1)
    _, ts_bin_data = compute_ece(all_labels, ts_probs, ts_preds, n_bins=15)

    with open(os.path.join(eval_dir, "calibration_data_tempscaled.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bin_lo", "bin_hi", "count", "avg_confidence", "avg_accuracy", "gap"])
        w.writeheader()
        w.writerows(ts_bin_data)
    plot_reliability_diagram(ts_bin_data, ts_ece, plot_dir,
                              filename="reliability_diagram_tempscaled.png")

    # Isotonic regression + Platt scaling (binary only)
    if num_classes == 2:
        try:
            from sklearn.isotonic import IsotonicRegression
            from sklearn.linear_model import LogisticRegression

            # Isotonic regression on P(malignant)
            pos_idx = 1
            raw_pos = all_probs[:, pos_idx]
            ir = IsotonicRegression(out_of_bounds="clip")
            ir.fit(raw_pos, all_labels)
            ir_pos = ir.predict(raw_pos)
            ir_probs = np.column_stack([1 - ir_pos, ir_pos])
            ir_preds = (ir_pos >= 0.5).astype(int)
            ir_ece, _ = compute_ece(all_labels, ir_probs, ir_preds, n_bins=15)
            ir_brier = compute_brier_score(all_labels, ir_probs, num_classes)
            metrics["ece_after_isotonic"] = ir_ece
            metrics["brier_after_isotonic"] = ir_brier

            # Platt scaling (logistic regression on logits)
            platt = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
            platt.fit(all_logits, all_labels)
            platt_probs = platt.predict_proba(all_logits)
            platt_preds = platt.predict(all_logits)
            platt_ece, _ = compute_ece(all_labels, platt_probs, platt_preds, n_bins=15)
            platt_brier = compute_brier_score(all_labels, platt_probs, num_classes)
            metrics["ece_after_platt"] = platt_ece
            metrics["brier_after_platt"] = platt_brier
        except ImportError:
            pass  # sklearn not available

    # Threshold optimization (binary only)
    if num_classes == 2:
        pos_label = class_names.index("malignant") if "malignant" in class_names else 1
        pos_probs_for_thresh = all_probs[:, pos_label]
        best_thresh, thresh_metrics = find_optimal_threshold(
            all_labels, pos_probs_for_thresh, pos_label)
        metrics["optimal_threshold"] = best_thresh
        for k, v in thresh_metrics.items():
            metrics[f"thresh_{k}"] = v
        print(f"\n  Optimal threshold: {best_thresh:.3f}")
        print(f"    Bal.Acc: {thresh_metrics['balanced_accuracy']:.4f} "
              f"(was {metrics['balanced_accuracy']:.4f})")
        print(f"    Sensitivity: {thresh_metrics['sensitivity']:.4f} "
              f"(was {metrics['sensitivity']:.4f})")
        print(f"    Specificity: {thresh_metrics['specificity']:.4f} "
              f"(was {metrics['specificity']:.4f})")

    # Test-Time Augmentation
    print("\n  Running TTA (6 augmentations)...")
    tta_logits, tta_labels, tta_preds, tta_probs, tta_energies = run_tta(
        model, loader, device)
    if num_classes == 2:
        tta_pos_probs = tta_probs[:, pos_label]
        tta_bin_m, _, _, _, _ = compute_binary_metrics(
            tta_labels, tta_preds, tta_pos_probs, pos_label)
        for k, v in tta_bin_m.items():
            if isinstance(v, (int, float)):
                metrics[f"tta_{k}"] = v

        # TTA + optimal threshold
        tta_thresh, tta_thresh_m = find_optimal_threshold(
            tta_labels, tta_pos_probs, pos_label)
        metrics["tta_optimal_threshold"] = tta_thresh
        for k, v in tta_thresh_m.items():
            metrics[f"tta_thresh_{k}"] = v

        print(f"  TTA accuracy: {tta_bin_m['accuracy']:.4f} (was {metrics['accuracy']:.4f})")
        print(f"  TTA bal.acc: {tta_bin_m['balanced_accuracy']:.4f}")
        print(f"  TTA+thresh bal.acc: {tta_thresh_m['balanced_accuracy']:.4f}")
    else:
        tta_multi = compute_multiclass_metrics(tta_labels, tta_preds, tta_probs, num_classes)
        for k, v in tta_multi.items():
            if isinstance(v, (int, float)):
                metrics[f"tta_{k}"] = v
        print(f"  TTA accuracy: {tta_multi['accuracy']:.4f} (was {metrics['accuracy']:.4f})")
        print(f"  TTA bal.acc: {tta_multi['balanced_accuracy']:.4f}")

    # Energy stats
    metrics["mean_energy"] = float(all_energies.mean())
    metrics["std_energy"] = float(all_energies.std())
    for c, name in enumerate(class_names):
        mask = all_labels == c
        if mask.sum() > 0:
            metrics[f"mean_energy_{name}"] = float(all_energies[mask].mean())

    # Confusion matrix
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t, p] += 1
    metrics["confusion_matrix"] = cm.tolist()

    with open(os.path.join(eval_dir, "confusion_matrix.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + class_names)
        for i, name in enumerate(class_names):
            w.writerow([name] + [str(cm[i, j]) for j in range(num_classes)])
    plot_confusion_matrix(cm, class_names, plot_dir)
    if num_classes > 2:
        plot_confusion_matrix_normalized(cm, class_names, plot_dir)

    # Energy histogram
    plot_energy_histogram(all_energies, all_labels, class_names, plot_dir)

    # Per-sample predictions
    with open(os.path.join(eval_dir, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        header = ["index", "true_label", "true_class", "pred_label", "pred_class",
                  "correct", "energy"] + [f"prob_{name}" for name in class_names]
        w.writerow(header)
        for i in range(len(all_labels)):
            row = [
                i,
                int(all_labels[i]),
                class_names[all_labels[i]],
                int(all_preds[i]),
                class_names[all_preds[i]],
                int(all_preds[i] == all_labels[i]),
                float(all_energies[i]),
            ] + [float(all_probs[i, c]) for c in range(num_classes)]
            w.writerow(row)

    # Save metrics JSON
    # Remove non-serializable items for JSON
    metrics_json = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float, str, bool, list)):
            metrics_json[k] = v
        elif isinstance(v, dict):
            metrics_json[k] = {str(kk): vv for kk, vv in v.items()}

    metrics_json["checkpoint"] = args.checkpoint
    metrics_json["split"] = args.split
    metrics_json["n_samples"] = len(all_labels)
    metrics_json["class_names"] = class_names
    metrics_json["train_args"] = train_args

    with open(os.path.join(eval_dir, "metrics.json"), "w") as f:
        json.dump(metrics_json, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS ({args.split}, n={len(all_labels)})")
    print(f"{'='*60}")
    for k in ["accuracy", "balanced_accuracy", "sensitivity", "specificity",
              "precision", "recall", "f1_macro", "roc_auc", "pr_auc",
              "macro_precision", "macro_recall", "macro_f1",
              "weighted_f1", "weighted_precision", "weighted_recall",
              "cohens_kappa", "top2_accuracy",
              "ece", "brier_score", "mean_energy",
              "temperature", "ece_after_tempscaling", "brier_after_tempscaling",
              "ece_after_isotonic", "brier_after_isotonic",
              "ece_after_platt", "brier_after_platt",
              "optimal_threshold", "thresh_balanced_accuracy",
              "thresh_sensitivity", "thresh_specificity",
              "tta_accuracy", "tta_balanced_accuracy",
              "tta_sensitivity", "tta_specificity",
              "tta_macro_f1", "tta_weighted_f1",
              "tta_thresh_balanced_accuracy", "tta_thresh_sensitivity",
              "tta_thresh_specificity"]:
        if k in metrics:
            print(f"  {k:30s}: {metrics[k]:.4f}")

    # Per-class breakdown for multiclass
    if num_classes > 2 and "per_class" in metrics:
        print(f"\n  {'CLASS':20s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'AUC':>6s} {'N':>5s}")
        print(f"  {'-'*50}")
        per_class_auc = metrics.get("per_class_auc", {})
        for c in range(num_classes):
            pc = metrics["per_class"].get(str(c), metrics["per_class"].get(c, {}))
            auc_c = per_class_auc.get(str(c), per_class_auc.get(c, 0))
            print(f"  {class_names[c]:20s} {pc.get('precision',0):6.3f} {pc.get('recall',0):6.3f} "
                  f"{pc.get('f1',0):6.3f} {auc_c:6.3f} {pc.get('support',0):5d}")

    print(f"{'='*60}")
    print(f"\nOutputs saved to: {eval_dir}/")


if __name__ == "__main__":
    main()

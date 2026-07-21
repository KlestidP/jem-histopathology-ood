"""
OOD (Out-of-Distribution) detection evaluation.

Compares multiple OOD scoring methods:
  1. Energy score: E(x) = -logsumexp(f(x))
  2. Softmax confidence: 1 - max(p(y|x))
  3. Temperature-scaled energy: E(x;T) = -T * log(sum(exp(f_i/T)))
  4. ReAct + Energy: clip penultimate activations, then energy score
  5. ReAct + Temp Energy: clip activations + temperature scaling
  6. KNN distance: k-th nearest neighbor distance in feature space

Usage:
    python ood_eval.py \
        --checkpoint runs/best_run/best_model.pt \
        --id-root /path/to/breakhis_binary_patient/val \
        --ood-root /path/to/ood_images \
        --output ood_results/jem_vs_baseline

    # Also pass --train-root to enable KNN (needs training features):
    python ood_eval.py \
        --checkpoint runs/best_run/best_model.pt \
        --id-root /path/to/breakhis_binary_patient/val \
        --ood-root /path/to/ood_images \
        --train-root /path/to/breakhis_binary_patient/train \
        --output ood_results/jem_advanced
"""

import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import roc_auc_score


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
# Feature extraction hook
# ------------------------------------------------------------------
class FeatureHook:
    """Hook to capture penultimate layer features (before fc)."""
    def __init__(self, module):
        self.features = None
        self.hook = module.register_forward_hook(self._hook_fn)

    def _hook_fn(self, module, input, output):
        # avgpool output is (B, 512, 1, 1), flatten to (B, 512)
        self.features = output.flatten(1)

    def remove(self):
        self.hook.remove()


# ------------------------------------------------------------------
# Scoring functions
# ------------------------------------------------------------------
@torch.no_grad()
def get_all_scores(model, loader, device, feat_hook, react_threshold=None, temperature=1.0):
    """Extract all OOD scores from a dataset.

    Returns dict with keys: energy, softmax, temp_energy, features
    If react_threshold is provided, also returns: react_energy, react_temp_energy
    """
    model.eval()
    all_energy = []
    all_softmax = []
    all_temp_energy = []
    all_react_energy = []
    all_react_temp_energy = []
    all_features = []

    for x, _ in loader:
        x = x.to(device)

        # --- Standard forward pass ---
        logits = model(x)
        features = feat_hook.features.clone()
        all_features.append(features.cpu().numpy())

        # Energy: E(x) = -logsumexp(f(x))
        energy = -torch.logsumexp(logits, dim=1)
        all_energy.append(energy.cpu().numpy())

        # Softmax: 1 - max(p(y|x))
        probs = F.softmax(logits, dim=1)
        max_conf = probs.max(dim=1)[0]
        all_softmax.append((1.0 - max_conf).cpu().numpy())

        # Temperature-scaled energy: E(x;T) = -T * logsumexp(f(x)/T)
        temp_energy = -temperature * torch.logsumexp(logits / temperature, dim=1)
        all_temp_energy.append(temp_energy.cpu().numpy())

        # --- ReAct: clip features and recompute logits ---
        if react_threshold is not None:
            clipped_features = torch.clamp(features, max=react_threshold)
            # Recompute logits from clipped features through fc layer
            react_logits = model.backbone.fc(clipped_features)

            react_energy = -torch.logsumexp(react_logits, dim=1)
            all_react_energy.append(react_energy.cpu().numpy())

            react_temp_energy = -temperature * torch.logsumexp(react_logits / temperature, dim=1)
            all_react_temp_energy.append(react_temp_energy.cpu().numpy())

    result = {
        "energy": np.concatenate(all_energy),
        "softmax": np.concatenate(all_softmax),
        "temp_energy": np.concatenate(all_temp_energy),
        "features": np.concatenate(all_features),
    }

    if react_threshold is not None:
        result["react_energy"] = np.concatenate(all_react_energy)
        result["react_temp_energy"] = np.concatenate(all_react_temp_energy)

    return result


@torch.no_grad()
def extract_features(model, loader, device, feat_hook):
    """Extract penultimate features for KNN fitting."""
    model.eval()
    all_features = []
    for x, _ in loader:
        x = x.to(device)
        _ = model(x)
        all_features.append(feat_hook.features.cpu().numpy())
    return np.concatenate(all_features)


@torch.no_grad()
def extract_features_with_labels(model, loader, device, feat_hook):
    """Extract penultimate features + labels. Needed for class-conditional methods
    like Mahalanobis where per-class statistics are required."""
    model.eval()
    all_features = []
    all_labels = []
    for x, y in loader:
        x = x.to(device)
        _ = model(x)
        all_features.append(feat_hook.features.cpu().numpy())
        all_labels.append(y.cpu().numpy())
    return np.concatenate(all_features), np.concatenate(all_labels)


def compute_react_threshold(train_features, percentile=90):
    """Compute ReAct clipping threshold from training features."""
    return float(np.percentile(train_features, percentile))


def compute_knn_scores(test_features, train_features, k=50):
    """Compute k-th nearest neighbor distance as OOD score.

    Higher distance = more likely OOD.
    Uses batched computation to avoid OOM on large datasets.
    """
    test_t = torch.from_numpy(test_features).float()
    train_t = torch.from_numpy(train_features).float()

    # Normalize features for cosine-like behavior
    test_t = F.normalize(test_t, dim=1)
    train_t = F.normalize(train_t, dim=1)

    all_knn_dist = []
    batch_size = 256

    for i in range(0, len(test_t), batch_size):
        batch = test_t[i:i + batch_size]
        # Euclidean distance to all training features
        dists = torch.cdist(batch, train_t)  # (batch, n_train)
        # k-th smallest distance
        kth_dist, _ = dists.kthvalue(k, dim=1)
        all_knn_dist.append(kth_dist.numpy())

    return np.concatenate(all_knn_dist)


# ------------------------------------------------------------------
# ViM: Virtual-logit Matching (Wang et al., CVPR 2022)
# ------------------------------------------------------------------
def fit_vim(train_features, fc_weight, fc_bias, principal_dim=256):
    """Fit ViM parameters from training features.

    ViM augments the energy score with the magnitude of the feature
    component lying in the residual (low-variance) subspace of the
    training feature distribution. Features that have large residual
    norm are far from the training feature manifold and likely OOD.

    Args:
        train_features: (N, D) numpy array of penultimate features
        fc_weight: (K, D) numpy array of FC layer weights
        fc_bias:   (K,) numpy array of FC layer bias
        principal_dim: dimension of the principal subspace to discard
                       (residual subspace has size D - principal_dim)

    Returns:
        dict with keys:
            mean:  (D,) feature mean
            NS:    (D, D - principal_dim) residual subspace basis
            alpha: scalar scaling for the virtual logit
    """
    D = train_features.shape[1]
    if principal_dim >= D:
        principal_dim = D - 1
    if principal_dim < 1:
        principal_dim = 1

    mean = train_features.mean(axis=0).astype(np.float64)
    centered = train_features.astype(np.float64) - mean

    # Eigendecomposition of the (D, D) covariance — fast for D=512
    cov = centered.T @ centered  # (D, D)
    eigvals, eigvecs = np.linalg.eigh(cov)  # ascending order

    # Bottom (D - principal_dim) eigenvectors form the residual basis
    n_residual = D - principal_dim
    NS = eigvecs[:, :n_residual]  # (D, n_residual)

    # Per-sample residual norms on the training set
    train_residuals = np.linalg.norm(centered @ NS, axis=1)  # (N,)

    # Per-sample max logit on the training set
    train_logits = train_features @ fc_weight.T + fc_bias  # (N, K)
    train_max_logits = train_logits.max(axis=1)  # (N,)

    # alpha rescales the virtual logit so its mean equals the mean max logit
    # (so the virtual logit is comparable in magnitude to real logits)
    eps = 1e-12
    alpha = float(train_max_logits.mean() / (train_residuals.mean() + eps))

    return {
        "mean": mean.astype(np.float32),
        "NS": NS.astype(np.float32),
        "alpha": alpha,
        "principal_dim": int(principal_dim),
        "residual_dim": int(n_residual),
    }


def compute_vim_scores(test_features, test_logits, vim_params):
    """Compute ViM OOD score for test samples.

    Score = -logsumexp(test_logits) + alpha * ||residual(test_features)||
    Higher = more OOD (matches the rest of this file's convention).
    """
    mean = vim_params["mean"]
    NS = vim_params["NS"]
    alpha = vim_params["alpha"]

    centered = test_features.astype(np.float32) - mean.astype(np.float32)
    residual_norm = np.linalg.norm(centered @ NS, axis=1)  # (N,)
    virtual_logit = alpha * residual_norm

    energy = -torch.logsumexp(torch.from_numpy(test_logits.astype(np.float32)), dim=1).numpy()

    return energy + virtual_logit


# ------------------------------------------------------------------
# Mahalanobis (Lee et al., NeurIPS 2018)
#   Class-conditional Gaussian with shared pooled covariance.
#   Score = min_c (x - mu_c)^T Sigma^-1 (x - mu_c)  (higher = more OOD)
# ------------------------------------------------------------------
def fit_mahalanobis(train_features, train_labels, num_classes, reg_lambda=1e-4,
                    l2_normalize=False):
    """Fit class-conditional means + shared pooled covariance.

    Args:
        train_features: (N, D) numpy array of features
        train_labels:   (N,) integer class labels in [0, num_classes)
        reg_lambda:     Tikhonov regularization on the pooled covariance
        l2_normalize:   if True, L2-normalize features first (= Mahalanobis++
                        per Müller & Hein, ICML 2025)

    Returns:
        dict with {class_means, inv_pooled_cov, l2_normalize}
    """
    X = train_features.astype(np.float64)
    if l2_normalize:
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        X = X / norms

    D = X.shape[1]
    class_means = np.zeros((num_classes, D), dtype=np.float64)
    centered_all = []
    for c in range(num_classes):
        mask = (train_labels == c)
        if not mask.any():
            # Unused class — set mean to global mean so min() over classes ignores it
            class_means[c] = X.mean(axis=0)
            continue
        feats_c = X[mask]
        class_means[c] = feats_c.mean(axis=0)
        centered_all.append(feats_c - class_means[c])

    centered = np.concatenate(centered_all, axis=0)
    pooled_cov = centered.T @ centered / max(len(centered), 1)
    pooled_cov = pooled_cov + reg_lambda * np.eye(D)
    inv_cov = np.linalg.inv(pooled_cov)

    return {
        "class_means":    class_means.astype(np.float32),
        "inv_pooled_cov": inv_cov.astype(np.float32),
        "l2_normalize":   bool(l2_normalize),
    }


def compute_mahalanobis_scores(features, maha_params):
    """Min over classes of Mahalanobis distance. Higher = more OOD."""
    X = features.astype(np.float32)
    if maha_params["l2_normalize"]:
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        X = X / norms

    means = maha_params["class_means"]      # (K, D)
    inv_cov = maha_params["inv_pooled_cov"]  # (D, D)

    # Vectorised: distances[n, c] = (x_n - mu_c)^T inv_cov (x_n - mu_c)
    X_inv = X @ inv_cov                              # (N, D)
    term_xx = (X_inv * X).sum(axis=1)[:, None]        # (N, 1)
    M_inv = means @ inv_cov                           # (K, D)
    term_xm = -2.0 * X @ M_inv.T                      # (N, K)
    term_mm = (M_inv * means).sum(axis=1)[None, :]    # (1, K)
    distances = term_xx + term_xm + term_mm           # (N, K)
    return distances.min(axis=1).astype(np.float32)


# ------------------------------------------------------------------
# GEN: Generalized Entropy (Liu, Lochman & Zach, CVPR 2023)
#   S_GEN(x) = sum_i p_i^gamma * (1 - p_i)^gamma
#   Small when softmax is peaked (ID, confident); large when flat (OOD).
#   Higher = more OOD in our convention.
# ------------------------------------------------------------------
def compute_gen_scores(logits, gamma=0.1, top_k=None):
    """Generalized entropy OOD score. `top_k=None` sums over all classes
    (appropriate for small K). For K >> 10, top-k variants are more common."""
    lg = torch.from_numpy(logits.astype(np.float32))
    # Softmax in log-space for numerical stability
    probs = F.softmax(lg, dim=1).numpy().astype(np.float64)
    if top_k is not None and 0 < top_k < probs.shape[1]:
        # Zero-out all but the top-k per row; renormalization is not applied
        # per the original paper (top-k raw probs are used).
        sort_idx = np.argsort(-probs, axis=1)
        mask = np.zeros_like(probs, dtype=bool)
        rows = np.arange(probs.shape[0])[:, None]
        mask[rows, sort_idx[:, :top_k]] = True
        probs = np.where(mask, probs, 0.0)
    # Avoid 0^0 = 1 via a tiny epsilon in the (1 - p_i)^gamma factor
    eps = 1e-12
    term = np.power(probs + eps, gamma) * np.power(1.0 - probs + eps, gamma)
    return term.sum(axis=1).astype(np.float32)


# ------------------------------------------------------------------
# NNGuide (Park, Jung & Teoh, ICCV 2023) — canonical formulation
#   Bank features are pre-scaled by the bank sample's own logsumexp
#   confidence (s_i). Top-k retrieval is therefore on confidence-scaled
#   cosine similarity, not on raw cosine. The final score multiplies
#   the top-k mean guidance by the test sample's own logsumexp confidence.
#   Reference: official code at github.com/roomo7time/nnguide
#     scaled_feas_train = feas_train * confs_train[:, None]
#     guidance = knn_score(scaled_feas_train, test_feats, k)
#     score = guidance * confs_test
#   We negate the ID-positive score for the OOD-positive convention.
# ------------------------------------------------------------------
def compute_nnguide_scores(test_features, test_logits,
                           train_features, train_logits, k=10):
    """NNGuide OOD score (canonical Park et al., ICCV 2023).

    `k` is the number of top training neighbours, ranked by confidence-scaled
    cosine similarity. `train_logits` are required so the bank can be
    pre-scaled by each train sample's own logsumexp confidence.
    """
    tf = F.normalize(torch.from_numpy(test_features.astype(np.float32)), dim=1)
    trf = F.normalize(torch.from_numpy(train_features.astype(np.float32)), dim=1)

    # Bank-side confidence: logsumexp on TRAIN logits (s_i for each bank sample).
    train_conf = torch.logsumexp(
        torch.from_numpy(train_logits.astype(np.float32)), dim=1
    )  # (N_train,)

    # Pre-scale bank features by their own confidence: B_i = s_i * z_hat_i
    scaled_trf = trf * train_conf[:, None]   # (N_train, D)

    # For each test sample: dot(z_hat_test, B_i) = s_i * cos(z_test, z_i).
    # Top-k by confidence-scaled similarity, then mean over those k values.
    batch = 256
    topk_means = []
    for i in range(0, len(tf), batch):
        chunk = tf[i:i + batch]
        sims = chunk @ scaled_trf.T                       # (b, N_train)
        topk, _ = sims.topk(k, dim=1, largest=True)
        topk_means.append(topk.mean(dim=1).numpy())
    guidance = np.concatenate(topk_means).astype(np.float32)  # (N_test,)

    # Test-side confidence (s_test): logsumexp on test logits.
    test_conf = torch.logsumexp(
        torch.from_numpy(test_logits.astype(np.float32)), dim=1
    ).numpy().astype(np.float32)

    # NNGuide ID-positive score: guidance * s_test -> negate for OOD-positive.
    return -(guidance * test_conf)


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------
def compute_auroc(id_scores, ood_scores):
    """AUROC via sklearn (Mann-Whitney U, tie-aware).

    Convention: OOD samples should have higher scores than ID samples,
    so we label OOD as the positive class (1) and ID as negative (0).
    sklearn's roc_auc_score handles ties correctly via midpoint ranks;
    the prior hand-rolled cumsum implementation was non-deterministic
    under heavy ties (e.g. JEM logit-compressed energies).
    """
    labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores]).astype(float)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def compute_fpr_at_tpr(id_scores, ood_scores, target_tpr=0.95):
    """FPR at given TPR on the OOD side.

    Threshold is chosen so that `target_tpr` fraction of OOD samples exceed it;
    FPR is the fraction of ID samples that *also* exceed it. Using strict `>`
    rather than `>=` so a sample tied with the threshold is counted as below
    threshold on the ID side — avoids the tie-ambiguity of the prior `>=` form.
    """
    ood = np.asarray(ood_scores, dtype=float)
    idn = np.asarray(id_scores, dtype=float)
    # target_tpr of OOD should be flagged: threshold = (1 - target_tpr)-quantile of OOD scores
    threshold = float(np.quantile(ood, 1.0 - target_tpr))
    return float((idn > threshold).mean())


# ------------------------------------------------------------------
# Temperature grid search
# ------------------------------------------------------------------
def find_best_temperature(id_energy_fn, ood_energy_fn, id_logits, ood_logits,
                          temps=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0)):
    """Grid search for best temperature on AUROC."""
    best_t = 1.0
    best_auroc = 0.0
    for t in temps:
        id_e = -t * torch.logsumexp(torch.from_numpy(id_logits) / t, dim=1).numpy()
        ood_e = -t * torch.logsumexp(torch.from_numpy(ood_logits) / t, dim=1).numpy()
        auroc = compute_auroc(id_e, ood_e)
        if auroc > best_auroc:
            best_auroc = auroc
            best_t = t
    return best_t, best_auroc


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="OOD evaluation (multi-method)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument("--id-root", type=str, required=True,
                        help="Path to ID validation set (ImageFolder format)")
    parser.add_argument("--ood-root", type=str, required=True,
                        help="Path to OOD image folder (ImageFolder format)")
    parser.add_argument("--train-root", type=str, default=None,
                        help="Path to training set (for KNN and ReAct threshold). "
                             "If not provided, KNN and ReAct use ID val features instead.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=None,
                        help="Temperature for energy scaling. If not set, grid-searches.")
    parser.add_argument("--react-percentile", type=float, default=90,
                        help="ReAct clipping percentile (default: 90)")
    parser.add_argument("--knn-k", type=int, default=50,
                        help="k for KNN scoring (default: 50)")
    parser.add_argument("--vim-dim", type=int, default=256,
                        help="ViM principal subspace dimension (default: 256). "
                             "Residual subspace = feature_dim - vim_dim. "
                             "Set to 0 to disable ViM.")
    parser.add_argument("--mahalanobis", action="store_true", default=True,
                        help="Enable Mahalanobis + Mahalanobis++ scoring (default: on). "
                             "Requires --train-root.")
    parser.add_argument("--no-mahalanobis", dest="mahalanobis", action="store_false",
                        help="Disable Mahalanobis scoring.")
    parser.add_argument("--maha-reg", type=float, default=1e-4,
                        help="Tikhonov regularisation on pooled covariance (default: 1e-4).")
    parser.add_argument("--gen", action="store_true", default=True,
                        help="Enable GEN scoring (default: on).")
    parser.add_argument("--no-gen", dest="gen", action="store_false",
                        help="Disable GEN scoring.")
    parser.add_argument("--gen-gamma", type=float, default=0.1,
                        help="GEN gamma parameter (default: 0.1 per Liu et al. CVPR 2023).")
    parser.add_argument("--gen-top-k", type=int, default=0,
                        help="GEN top-k (0 = sum over all classes; appropriate for small K).")
    parser.add_argument("--nnguide", action="store_true", default=True,
                        help="Enable NNGuide scoring (default: on). Requires --train-root.")
    parser.add_argument("--no-nnguide", dest="nnguide", action="store_false",
                        help="Disable NNGuide scoring.")
    parser.add_argument("--nnguide-k", type=int, default=10,
                        help="NNGuide top-K cosine neighbours (default: 10).")
    parser.add_argument("--output", type=str, default="ood_results")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = ckpt.get("args", {})
    class_names = ckpt.get("classes", [])
    num_classes = len(class_names)

    print(f"Loaded: {args.checkpoint}")
    print(f"  Classes: {class_names}, spectral_norm={train_args.get('spectral_norm', False)}")

    # Reconstruct model
    use_sn = train_args.get("spectral_norm", False)
    model = ResNetJEM(num_classes=num_classes, pretrained=False, use_spectral_norm=use_sn)

    if "ema" in ckpt:
        model.load_state_dict(ckpt["ema"], strict=True)
        print("  Loaded EMA weights")
    else:
        model.load_state_dict(ckpt["model"], strict=True)
        print("  Loaded model weights")
    model.to(device)
    model.eval()

    # Register feature hook on avgpool (penultimate layer)
    feat_hook = FeatureHook(model.backbone.avgpool)

    # Transforms
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    image_size = train_args.get("image_size", 224)

    tfm = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Load datasets
    id_data = datasets.ImageFolder(root=args.id_root, transform=tfm)
    ood_data = datasets.ImageFolder(root=args.ood_root, transform=tfm)

    id_loader = DataLoader(id_data, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers)
    ood_loader = DataLoader(ood_data, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    print(f"  ID: {len(id_data)} images ({args.id_root})")
    print(f"  OOD: {len(ood_data)} images ({args.ood_root})")

    # ---- Step 1: Get reference features for ReAct threshold and KNN ----
    if args.train_root:
        print("Extracting training features for KNN and ReAct...")
        train_data = datasets.ImageFolder(root=args.train_root, transform=tfm)
        train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers)
        # Extract features AND labels so Mahalanobis can compute per-class means.
        train_features, train_labels = extract_features_with_labels(
            model, train_loader, device, feat_hook)
        print(f"  Training features: {train_features.shape}, labels: {train_labels.shape}")
    else:
        train_features = None
        train_labels = None

    # ---- Step 2: Compute ReAct threshold ----
    if train_features is not None:
        react_thresh = compute_react_threshold(train_features, args.react_percentile)
    else:
        # Use ID features to estimate threshold (less ideal but functional)
        print("Extracting ID features for ReAct threshold...")
        id_feats_for_react = extract_features(model, id_loader, device, feat_hook)
        react_thresh = compute_react_threshold(id_feats_for_react, args.react_percentile)

    print(f"  ReAct threshold (p{args.react_percentile}): {react_thresh:.4f}")

    # ---- Step 3: Compute all scores ----
    # Use a default temperature; we'll grid-search after
    default_temp = args.temperature if args.temperature else 1.0

    print("Computing ID scores...")
    id_scores = get_all_scores(model, id_loader, device, feat_hook,
                               react_threshold=react_thresh, temperature=default_temp)
    print("Computing OOD scores...")
    ood_scores = get_all_scores(model, ood_loader, device, feat_hook,
                                react_threshold=react_thresh, temperature=default_temp)

    # ---- Step 4: Grid-search temperature if not specified ----
    if args.temperature is None:
        # Save logits for grid search by recomputing from features
        # Use stored features to recompute logits
        fc_weight = model.backbone.fc.weight.data.cpu()
        fc_bias = model.backbone.fc.bias.data.cpu()

        id_logits = id_scores["features"] @ fc_weight.numpy().T + fc_bias.numpy()
        ood_logits = ood_scores["features"] @ fc_weight.numpy().T + fc_bias.numpy()

        # Grid search for plain energy
        best_temp, best_auroc = find_best_temperature(
            None, None, id_logits, ood_logits,
            temps=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0)
        )
        print(f"  Best temperature (energy): T={best_temp} -> AUROC={best_auroc:.4f}")

        # Recompute temp-scaled scores with best T
        id_scores["temp_energy"] = -best_temp * torch.logsumexp(
            torch.from_numpy(id_logits) / best_temp, dim=1).numpy()
        ood_scores["temp_energy"] = -best_temp * torch.logsumexp(
            torch.from_numpy(ood_logits) / best_temp, dim=1).numpy()

        # Grid search for ReAct + temp energy
        # Recompute react logits from clipped features
        id_clipped = np.clip(id_scores["features"], a_min=None, a_max=react_thresh)
        ood_clipped = np.clip(ood_scores["features"], a_min=None, a_max=react_thresh)
        id_react_logits = id_clipped @ fc_weight.numpy().T + fc_bias.numpy()
        ood_react_logits = ood_clipped @ fc_weight.numpy().T + fc_bias.numpy()

        best_react_temp, best_react_auroc = find_best_temperature(
            None, None, id_react_logits, ood_react_logits,
            temps=(0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0)
        )
        print(f"  Best temperature (ReAct+energy): T={best_react_temp} -> AUROC={best_react_auroc:.4f}")

        id_scores["react_temp_energy"] = -best_react_temp * torch.logsumexp(
            torch.from_numpy(id_react_logits) / best_react_temp, dim=1).numpy()
        ood_scores["react_temp_energy"] = -best_react_temp * torch.logsumexp(
            torch.from_numpy(ood_react_logits) / best_react_temp, dim=1).numpy()
    else:
        best_temp = args.temperature
        best_react_temp = args.temperature

    # ---- Step 5: KNN scoring ----
    if train_features is not None:
        print(f"Computing KNN scores (k={args.knn_k})...")
        id_knn = compute_knn_scores(id_scores["features"], train_features, k=args.knn_k)
        ood_knn = compute_knn_scores(ood_scores["features"], train_features, k=args.knn_k)
    else:
        # Use ID features as reference (less ideal)
        print(f"Computing KNN scores using ID features as reference (k={args.knn_k})...")
        id_knn = compute_knn_scores(id_scores["features"], id_scores["features"], k=args.knn_k)
        ood_knn = compute_knn_scores(ood_scores["features"], id_scores["features"], k=args.knn_k)

    # ---- Step 5b: ViM (needs train_features and FC weights) ----
    id_vim = None
    ood_vim = None
    vim_params = None
    if train_features is not None and args.vim_dim > 0:
        print(f"Fitting ViM (principal_dim={args.vim_dim})...")
        fc_w = model.backbone.fc.weight.data.cpu().numpy()
        fc_b = model.backbone.fc.bias.data.cpu().numpy()
        vim_params = fit_vim(train_features, fc_w, fc_b, principal_dim=args.vim_dim)
        print(f"  alpha={vim_params['alpha']:.4f}, residual_dim={vim_params['residual_dim']}")

        # Recompute test logits from features (avoids needing to store logits)
        id_logits_for_vim = id_scores["features"] @ fc_w.T + fc_b
        ood_logits_for_vim = ood_scores["features"] @ fc_w.T + fc_b
        id_vim = compute_vim_scores(id_scores["features"], id_logits_for_vim, vim_params)
        ood_vim = compute_vim_scores(ood_scores["features"], ood_logits_for_vim, vim_params)
        print(f"  ViM AUROC = {compute_auroc(id_vim, ood_vim):.4f}")

    # ---- Step 5c: Mahalanobis + Mahalanobis++ (needs train features and labels) ----
    id_maha = ood_maha = None
    id_maha_pp = ood_maha_pp = None
    if train_features is not None and train_labels is not None and args.mahalanobis:
        print(f"Fitting Mahalanobis (reg={args.maha_reg})...")
        maha_params = fit_mahalanobis(train_features, train_labels, num_classes,
                                       reg_lambda=args.maha_reg, l2_normalize=False)
        id_maha  = compute_mahalanobis_scores(id_scores["features"],  maha_params)
        ood_maha = compute_mahalanobis_scores(ood_scores["features"], maha_params)
        print(f"  Mahalanobis AUROC = {compute_auroc(id_maha, ood_maha):.4f}")

        print("Fitting Mahalanobis++ (L2-normalised features)...")
        maha_pp_params = fit_mahalanobis(train_features, train_labels, num_classes,
                                         reg_lambda=args.maha_reg, l2_normalize=True)
        id_maha_pp  = compute_mahalanobis_scores(id_scores["features"],  maha_pp_params)
        ood_maha_pp = compute_mahalanobis_scores(ood_scores["features"], maha_pp_params)
        print(f"  Mahalanobis++ AUROC = {compute_auroc(id_maha_pp, ood_maha_pp):.4f}")

    # ---- Step 5d: GEN (post-hoc, needs only logits) ----
    id_gen = ood_gen = None
    if args.gen:
        print(f"Computing GEN scores (gamma={args.gen_gamma}"
              f"{', top_k='+str(args.gen_top_k) if args.gen_top_k > 0 else ''})...")
        fc_w = model.backbone.fc.weight.data.cpu().numpy()
        fc_b = model.backbone.fc.bias.data.cpu().numpy()
        id_logits  = id_scores["features"]  @ fc_w.T + fc_b
        ood_logits = ood_scores["features"] @ fc_w.T + fc_b
        top_k = args.gen_top_k if args.gen_top_k > 0 else None
        id_gen  = compute_gen_scores(id_logits,  gamma=args.gen_gamma, top_k=top_k)
        ood_gen = compute_gen_scores(ood_logits, gamma=args.gen_gamma, top_k=top_k)
        print(f"  GEN AUROC = {compute_auroc(id_gen, ood_gen):.4f}")

    # ---- Step 5e: NNGuide (canonical: bank pre-scaled by train logsumexp) ----
    id_nng = ood_nng = None
    if train_features is not None and args.nnguide:
        print(f"Computing NNGuide scores (k={args.nnguide_k})...")
        fc_w = model.backbone.fc.weight.data.cpu().numpy()
        fc_b = model.backbone.fc.bias.data.cpu().numpy()
        id_logits     = id_scores["features"]  @ fc_w.T + fc_b
        ood_logits    = ood_scores["features"] @ fc_w.T + fc_b
        train_logits  = train_features         @ fc_w.T + fc_b
        id_nng  = compute_nnguide_scores(id_scores["features"],  id_logits,
                                          train_features, train_logits,
                                          k=args.nnguide_k)
        ood_nng = compute_nnguide_scores(ood_scores["features"], ood_logits,
                                          train_features, train_logits,
                                          k=args.nnguide_k)
        print(f"  NNGuide AUROC = {compute_auroc(id_nng, ood_nng):.4f}")

    # ---- Step 6: Compute all metrics ----
    methods = {
        "Energy": ("energy", "energy"),
        "Softmax": ("softmax", "softmax"),
        f"Temp Energy (T={best_temp})": ("temp_energy", "temp_energy"),
        "ReAct + Energy": ("react_energy", "react_energy"),
        f"ReAct + Temp (T={best_react_temp})": ("react_temp_energy", "react_temp_energy"),
        f"KNN (k={args.knn_k})": (None, None),  # handled separately
    }
    if id_vim is not None:
        methods[f"ViM (D_p={vim_params['principal_dim']})"] = (None, None)  # handled separately
    if id_maha is not None:
        methods["Mahalanobis"] = (None, None)
    if id_maha_pp is not None:
        methods["Mahalanobis++"] = (None, None)
    if id_gen is not None:
        methods[f"GEN (g={args.gen_gamma})"] = (None, None)
    if id_nng is not None:
        methods[f"NNGuide (k={args.nnguide_k})"] = (None, None)

    results = {
        "checkpoint": args.checkpoint,
        "id_root": args.id_root,
        "ood_root": args.ood_root,
        "n_id": len(id_data),
        "n_ood": len(ood_data),
        "temperature": best_temp,
        "react_temperature": best_react_temp,
        "react_percentile": args.react_percentile,
        "react_threshold": react_thresh,
        "knn_k": args.knn_k,
        "train_root": args.train_root,
    }
    if vim_params is not None:
        results["vim_principal_dim"] = vim_params["principal_dim"]
        results["vim_residual_dim"] = vim_params["residual_dim"]
        results["vim_alpha"] = vim_params["alpha"]

    print(f"\n{'='*65}")
    print(f"OOD DETECTION RESULTS")
    print(f"{'='*65}")
    print(f"  {'Method':35s} {'AUROC':>10s} {'FPR@95':>10s}")
    print(f"  {'-'*55}")

    # Dispatch table for methods whose score arrays aren't stored inside id_scores/ood_scores
    special = {
        "KNN":           (id_knn,     ood_knn),
        "ViM":           (id_vim,     ood_vim),
        "Mahalanobis++": (id_maha_pp, ood_maha_pp),  # test this one first (substring issue)
        "Mahalanobis":   (id_maha,    ood_maha),
        "NNGuide":       (id_nng,     ood_nng),
        "GEN":           (id_gen,     ood_gen),
    }

    for method_name, (id_key, ood_key) in methods.items():
        handled = False
        # Longer keys first, so "Mahalanobis++" matches before "Mahalanobis".
        for key in special:
            if method_name.startswith(key):
                id_s, ood_s = special[key]
                if id_s is None or ood_s is None:
                    handled = True
                    break
                auroc = compute_auroc(id_s, ood_s)
                fpr95 = compute_fpr_at_tpr(id_s, ood_s)
                handled = True
                break
        if not handled:
            auroc = compute_auroc(id_scores[id_key], ood_scores[ood_key])
            fpr95 = compute_fpr_at_tpr(id_scores[id_key], ood_scores[ood_key])
        elif id_s is None or ood_s is None:
            continue  # method enabled but scores missing (should not happen)

        safe_name = method_name.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        results[f"auroc_{safe_name}"] = auroc
        results[f"fpr95_{safe_name}"] = fpr95

        print(f"  {method_name:35s} {auroc:10.4f} {fpr95:10.4f}")

    print(f"{'='*65}")

    # ---- Save outputs ----
    os.makedirs(args.output, exist_ok=True)

    with open(os.path.join(args.output, "ood_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Save scores for later analysis
    np.save(os.path.join(args.output, "id_energy.npy"), id_scores["energy"])
    np.save(os.path.join(args.output, "ood_energy.npy"), ood_scores["energy"])
    np.save(os.path.join(args.output, "id_knn.npy"), id_knn)
    np.save(os.path.join(args.output, "ood_knn.npy"), ood_knn)
    if id_vim is not None:
        np.save(os.path.join(args.output, "id_vim.npy"), id_vim)
        np.save(os.path.join(args.output, "ood_vim.npy"), ood_vim)
    if id_maha is not None:
        np.save(os.path.join(args.output, "id_maha.npy"), id_maha)
        np.save(os.path.join(args.output, "ood_maha.npy"), ood_maha)
    if id_maha_pp is not None:
        np.save(os.path.join(args.output, "id_maha_pp.npy"), id_maha_pp)
        np.save(os.path.join(args.output, "ood_maha_pp.npy"), ood_maha_pp)
    if id_gen is not None:
        np.save(os.path.join(args.output, "id_gen.npy"), id_gen)
        np.save(os.path.join(args.output, "ood_gen.npy"), ood_gen)
    if id_nng is not None:
        np.save(os.path.join(args.output, "id_nnguide.npy"), id_nng)
        np.save(os.path.join(args.output, "ood_nnguide.npy"), ood_nng)

    # ---- Plots ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))

        plot_data = [
            (0, 0, id_scores["energy"], ood_scores["energy"], "Energy", "Energy Score"),
            (0, 1, id_scores["softmax"], ood_scores["softmax"], "Softmax", "1 - max(softmax)"),
            (0, 2, id_scores["temp_energy"], ood_scores["temp_energy"],
             f"Temp Energy (T={best_temp})", "Scaled Energy"),
            (1, 0, id_scores["react_energy"], ood_scores["react_energy"],
             "ReAct + Energy", "Energy Score"),
            (1, 1, id_scores["react_temp_energy"], ood_scores["react_temp_energy"],
             f"ReAct + Temp (T={best_react_temp})", "Scaled Energy"),
            (1, 2, id_knn, ood_knn, f"KNN (k={args.knn_k})", "KNN Distance"),
        ]

        for row, col, id_s, ood_s, title, xlabel in plot_data:
            ax = axes[row][col]
            auroc = compute_auroc(id_s, ood_s)
            ax.hist(id_s, bins=80, alpha=0.5, label="ID (BreaKHis)", density=True, color="steelblue")
            ax.hist(ood_s, bins=80, alpha=0.5, label="OOD (CRC)", density=True, color="coral")
            ax.set(xlabel=xlabel, ylabel="Density", title=f"{title}\nAUROC={auroc:.4f}")
            ax.legend(fontsize=8)

        fig.suptitle("OOD Detection: ID (BreaKHis) vs OOD (NCT-CRC-HE-100K)", fontsize=14, y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(args.output, "ood_distributions.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved ood_distributions.png")
    except ImportError:
        pass

    print(f"Outputs saved to: {args.output}/")

    feat_hook.remove()


if __name__ == "__main__":
    main()

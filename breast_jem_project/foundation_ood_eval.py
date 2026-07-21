"""OOD evaluation using pre-extracted foundation-model features.

Given three .npz files (train/id-val/ood) produced by foundation_features_extract.py,
trains a linear probe on the train features and computes the full set of
post-hoc OOD scores against the id-val and ood feature sets.

Usage:
    python foundation_ood_eval.py \\
        --train-features summary/phikon_v2/nct_train.npz \\
        --id-features    summary/phikon_v2/nct_val.npz \\
        --ood-features   summary/phikon_v2/lc25000_lung.npz \\
        --output         runs_phikon_v2/ood_lc25000_lung

Scorer set (matches what ood_eval.py uses for ResNet-18 cells):
    Energy, Softmax, KNN, ViM, Mahalanobis, Mahalanobis++, GEN, NNGuide

Omits Temp Energy / ReAct variants because they require extra per-cell
tuning that doesn't translate cleanly to a linear-probe logit space.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJ = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ))

# Import scoring primitives so we produce numbers directly comparable to
# our ResNet-18 ood_metrics.json outputs.
from ood_eval import (  # noqa: E402
    compute_auroc, compute_fpr_at_tpr,
    compute_knn_scores,
    fit_vim, compute_vim_scores,
    fit_mahalanobis, compute_mahalanobis_scores,
    compute_gen_scores, compute_nnguide_scores,
)


def load_npz(path: str) -> dict:
    d = np.load(path, allow_pickle=True)
    return {
        "features":    d["features"],
        "labels":      d["labels"] if "labels" in d.files else None,
        "class_names": list(d["class_names"]) if "class_names" in d.files else [],
        "model":       str(d["model"]) if "model" in d.files else "unknown",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-features", required=True, help="npz from foundation_features_extract on the ID train split.")
    ap.add_argument("--id-features",    required=True, help="npz from the ID val split.")
    ap.add_argument("--ood-features",   required=True, help="npz from the OOD split.")
    ap.add_argument("--output",         required=True, help="Output directory (will write ood_metrics.json + score .npy files).")
    ap.add_argument("--knn-k",          type=int, default=50)
    ap.add_argument("--vim-dim",        type=int, default=None,
                    help="Principal subspace dim for ViM. Default: max(D/2, 256).")
    ap.add_argument("--probe-C",        type=float, default=1.0,
                    help="Inverse regularisation for sklearn LogisticRegression.")
    ap.add_argument("--probe-max-iter", type=int, default=2000)
    args = ap.parse_args()

    train  = load_npz(args.train_features)
    id_val = load_npz(args.id_features)
    ood    = load_npz(args.ood_features)

    train_X, train_y = train["features"].astype(np.float32), train["labels"].astype(np.int64)
    id_X,    id_y    = id_val["features"].astype(np.float32), id_val["labels"].astype(np.int64)
    ood_X            = ood["features"].astype(np.float32)

    D = train_X.shape[1]
    num_classes = int(train_y.max()) + 1

    vim_dim = args.vim_dim if args.vim_dim is not None else min(D - 1, max(256, D // 2))

    print(f"Feature dim         : {D}")
    print(f"Train features      : {train_X.shape}  ({train['model']})")
    print(f"ID val features     : {id_X.shape}")
    print(f"OOD features        : {ood_X.shape}")
    print(f"Num classes         : {num_classes}")
    print(f"ViM principal dim   : {vim_dim}  (residual = {D - vim_dim})")

    # --- Linear probe ----------------------------------------------------
    print("\nTraining linear probe (logistic regression)...")
    # Note: `multi_class="multinomial"` was removed in sklearn 1.7; the
    # default behaviour for the lbfgs solver on a multiclass target is
    # multinomial, so we rely on that.
    clf = LogisticRegression(
        C=args.probe_C,
        max_iter=args.probe_max_iter,
        n_jobs=-1,
        solver="lbfgs",
    )
    clf.fit(train_X, train_y)
    val_acc = float(clf.score(id_X, id_y))
    print(f"  Linear probe val accuracy: {val_acc:.4f}")

    # Per-class accuracy
    val_preds = clf.predict(id_X)
    per_class_acc = {}
    for c in range(num_classes):
        mask = (id_y == c)
        if mask.any():
            per_class_acc[int(c)] = float((val_preds[mask] == c).mean())
    bal_acc = float(np.mean(list(per_class_acc.values())))
    print(f"  Linear probe bal  accuracy: {bal_acc:.4f}")

    W = clf.coef_.astype(np.float32)       # (K, D)
    b = clf.intercept_.astype(np.float32)  # (K,)

    # Compute logits from features
    id_logits  = (id_X  @ W.T + b).astype(np.float32)
    ood_logits = (ood_X @ W.T + b).astype(np.float32)

    # --- Scoring ---------------------------------------------------------
    results = {
        "train_features":  args.train_features,
        "id_features":     args.id_features,
        "ood_features":    args.ood_features,
        "n_train":         int(len(train_X)),
        "n_id":            int(len(id_X)),
        "n_ood":           int(len(ood_X)),
        "feature_dim":     int(D),
        "num_classes":     int(num_classes),
        "vim_dim":         int(vim_dim),
        "knn_k":           int(args.knn_k),
        "model":           train["model"],
        "probe_val_accuracy":    val_acc,
        "probe_val_bal_accuracy": bal_acc,
        "probe_per_class_accuracy": per_class_acc,
        "probe_C":         args.probe_C,
    }

    scores = {}   # kept for npy dump

    # Energy = -logsumexp(logits)
    id_energy  = (-torch.logsumexp(torch.from_numpy(id_logits),  dim=1)).numpy()
    ood_energy = (-torch.logsumexp(torch.from_numpy(ood_logits), dim=1)).numpy()
    scores["energy"] = (id_energy, ood_energy)

    # Softmax = 1 - max(softmax)
    id_sm  = F.softmax(torch.from_numpy(id_logits),  dim=1).numpy()
    ood_sm = F.softmax(torch.from_numpy(ood_logits), dim=1).numpy()
    scores["softmax"] = (1.0 - id_sm.max(axis=1), 1.0 - ood_sm.max(axis=1))

    # KNN (L2-normalised features, k-th neighbour distance)
    print("\nComputing KNN scores...")
    scores["knn"] = (
        compute_knn_scores(id_X,  train_X, k=args.knn_k),
        compute_knn_scores(ood_X, train_X, k=args.knn_k),
    )

    # ViM (use linear-probe weights as the FC layer ViM expects)
    print("Fitting ViM...")
    vim_params = fit_vim(train_X, W, b, principal_dim=vim_dim)
    print(f"  alpha={vim_params['alpha']:.4f}, residual_dim={vim_params['residual_dim']}")
    scores["vim"] = (
        compute_vim_scores(id_X,  id_logits,  vim_params),
        compute_vim_scores(ood_X, ood_logits, vim_params),
    )
    results["vim_alpha"] = float(vim_params["alpha"])

    # Mahalanobis + Mahalanobis++
    print("Fitting Mahalanobis + Mahalanobis++...")
    maha  = fit_mahalanobis(train_X, train_y, num_classes, l2_normalize=False)
    mahapp = fit_mahalanobis(train_X, train_y, num_classes, l2_normalize=True)
    scores["maha"]    = (compute_mahalanobis_scores(id_X,  maha),   compute_mahalanobis_scores(ood_X, maha))
    scores["maha_pp"] = (compute_mahalanobis_scores(id_X,  mahapp), compute_mahalanobis_scores(ood_X, mahapp))

    # GEN
    print("Computing GEN...")
    scores["gen"] = (
        compute_gen_scores(id_logits),
        compute_gen_scores(ood_logits),
    )

    # NNGuide (canonical: bank pre-scaled by train-side logsumexp confidence)
    print("Computing NNGuide...")
    train_logits = (train_X @ W.T + b).astype(np.float32)
    scores["nnguide"] = (
        compute_nnguide_scores(id_X,  id_logits,  train_X, train_logits),
        compute_nnguide_scores(ood_X, ood_logits, train_X, train_logits),
    )

    # --- Print + collect metrics ----------------------------------------
    print(f"\n{'='*72}")
    print(f"OOD DETECTION (Foundation model: {train['model']})")
    print(f"{'='*72}")
    print(f"  {'Method':22s} {'AUROC':>10s} {'FPR@95':>10s}")
    print(f"  {'-'*44}")

    # Canonical names matching the aggregator matchers
    method_display = [
        ("energy",   "Energy",          "auroc_Energy",           "fpr95_Energy"),
        ("softmax",  "Softmax",         "auroc_Softmax",          "fpr95_Softmax"),
        ("knn",      f"KNN (k={args.knn_k})", f"auroc_KNN_k{args.knn_k}", f"fpr95_KNN_k{args.knn_k}"),
        ("vim",      f"ViM (D_p={vim_dim})", f"auroc_ViM_D_p{vim_dim}", f"fpr95_ViM_D_p{vim_dim}"),
        ("maha",     "Mahalanobis",     "auroc_Mahalanobis",      "fpr95_Mahalanobis"),
        ("maha_pp",  "Mahalanobis++",   "auroc_Mahalanobis++",    "fpr95_Mahalanobis++"),
        ("gen",      "GEN (g=0.1)",     "auroc_GEN_g0.1",         "fpr95_GEN_g0.1"),
        ("nnguide",  "NNGuide (k=10)",  "auroc_NNGuide_k10",      "fpr95_NNGuide_k10"),
    ]

    for score_key, display, auroc_key, fpr_key in method_display:
        id_s, ood_s = scores[score_key]
        auroc = compute_auroc(id_s, ood_s)
        fpr95 = compute_fpr_at_tpr(id_s, ood_s)
        results[auroc_key] = auroc
        results[fpr_key]   = fpr95
        print(f"  {display:22s} {auroc:10.4f} {fpr95:10.4f}")

    # --- Save ------------------------------------------------------------
    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "ood_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    for k, (id_s, ood_s) in scores.items():
        np.save(out_dir / f"id_{k}.npy",  id_s)
        np.save(out_dir / f"ood_{k}.npy", ood_s)

    print(f"\nSaved {out_dir}/ood_metrics.json")
    print(f"     {out_dir}/id_*.npy, ood_*.npy")


if __name__ == "__main__":
    main()

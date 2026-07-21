"""End-to-end OOD evaluation for a UNI + LoRA + JEM checkpoint produced by main_uni.py.

Given a trained checkpoint and ImageFolder paths for train / ID-val / OOD,
this script:
  1. Rebuilds UNI + LoRA adapters + classifier head from the checkpoint.
  2. Extracts penultimate features + logits on all three splits.
  3. Computes the 8-scorer grid (Energy, Softmax, KNN, ViM, Mahalanobis,
     Mahalanobis++, GEN, NNGuide) using the TRAINED head's W,b — not a
     fresh linear probe. This is the difference from foundation_ood_eval.py.
  4. Writes ood_metrics.json in the same key convention as ood_eval.py, so
     aggregate_lc25000_ood.py / aggregate_corrupted_ood.py can consume it
     without changes (just add the new family + timestamp to the FAMILIES dict).

Usage:
  python uni_ood_eval.py \
      --checkpoint runs_nct9_uni_lora_jem/<timestamp>/best_model.pt \
      --train-root /path/to/nct_crc_9class/train \
      --id-val-root /path/to/nct_crc_9class/val \
      --ood-root /path/to/lc25000_clean/lung/val \
      --output runs_nct9_uni_lora_jem/<timestamp>/ood_lc25000_lung
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

PROJ = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ))

# Reuse the scoring primitives that produce numbers directly comparable
# to our ResNet-18 ood_metrics.json cells.
from ood_eval import (  # noqa: E402
    compute_auroc, compute_fpr_at_tpr,
    compute_knn_scores,
    fit_vim, compute_vim_scores,
    fit_mahalanobis, compute_mahalanobis_scores,
    compute_gen_scores, compute_nnguide_scores,
)

UNI_MEAN = (0.485, 0.456, 0.406)
UNI_STD = (0.229, 0.224, 0.225)


def build_val_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(UNI_MEAN, UNI_STD),
    ])


def load_model(ckpt_path: str, device: str):
    """Reconstruct UNIJEM from a main_uni.py checkpoint."""
    from main_uni import UNIJEM
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    classes = ckpt["classes"]
    num_classes = len(classes)

    model = UNIJEM(
        num_classes=num_classes,
        lora_r=args.get("lora_r", 32),
        lora_alpha=args.get("lora_alpha", 64),
        lora_dropout=args.get("lora_dropout", 0.05),
        lora_last_n_blocks=args.get("lora_last_n_blocks", 6),
    )
    # Load LoRA adapter weights (non-LoRA trunk weights are already loaded from HF in __init__)
    trunk_state = model.trunk.state_dict()
    for k, v in ckpt["model"]["trunk_lora_state"].items():
        if k in trunk_state:
            trunk_state[k] = v
        else:
            print(f"[uni_ood] warning: key missing in current model: {k}", file=sys.stderr)
    model.trunk.load_state_dict(trunk_state, strict=False)
    # Load FC head
    model.fc.load_state_dict(ckpt["model"]["fc_state"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, classes


@torch.no_grad()
def extract_features_logits(model, loader, device):
    feats, logits, labels = [], [], []
    for x, y in tqdm(loader, desc="extract"):
        x = x.to(device, non_blocking=True)
        lg, ft = model(x, return_features=True)
        feats.append(ft.detach().float().cpu().numpy())
        logits.append(lg.detach().float().cpu().numpy())
        labels.append(y.numpy())
    return (np.concatenate(feats, axis=0),
            np.concatenate(logits, axis=0),
            np.concatenate(labels, axis=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--train-root", type=str, required=True, help="ImageFolder used to fit ViM/Maha/KNN")
    ap.add_argument("--id-val-root", type=str, required=True, help="ImageFolder for ID-val scoring")
    ap.add_argument("--ood-root", type=str, required=True, help="ImageFolder for OOD samples")
    ap.add_argument("--output", type=str, required=True, help="Output directory (ood_metrics.json written here)")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--knn-k", type=int, default=50)
    ap.add_argument("--vim-dim", type=int, default=256)
    ap.add_argument("--nnguide-k", type=int, default=10)
    ap.add_argument("--gen-gamma", type=float, default=0.1)
    ap.add_argument("--maha-reg", type=float, default=1e-4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--feature-cache-dir", type=str, default=None,
                    help="If set, train + ID-val features+logits are cached as .npz under "
                         "this dir keyed by (checkpoint, train_root, id_val_root). Subsequent "
                         "calls with the same triple skip the 20-min re-extraction. OOD features "
                         "are always extracted fresh because OOD root differs per call.")
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"[uni_ood] loading checkpoint {args.checkpoint}")
    model, classes = load_model(args.checkpoint, args.device)
    num_classes = len(classes)

    tfm = build_val_transform(args.image_size)
    def loader(root):
        ds = datasets.ImageFolder(root, transform=tfm)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True)

    # Train + ID-val feature extraction (cacheable; OOD is always fresh)
    cache_train = cache_idval = None
    if args.feature_cache_dir:
        import hashlib
        cache_dir = Path(args.feature_cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
        key_src = f"{args.checkpoint}|{args.train_root}|{args.id_val_root}|{args.image_size}"
        h = hashlib.sha1(key_src.encode()).hexdigest()[:12]
        cache_train = cache_dir / f"train_{h}.npz"
        cache_idval = cache_dir / f"idval_{h}.npz"

    if cache_train is not None and cache_train.exists() and cache_idval.exists():
        print(f"[uni_ood] loading cached train + ID-val features from {cache_train.parent}")
        td = np.load(cache_train)
        train_feats, train_logits, train_labels = td["features"], td["logits"], td["labels"]
        vd = np.load(cache_idval)
        id_feats, id_logits = vd["features"], vd["logits"]
    else:
        print(f"[uni_ood] extracting train features...")
        train_feats, train_logits, train_labels = extract_features_logits(model, loader(args.train_root), args.device)
        print(f"[uni_ood] extracting ID-val features...")
        id_feats, id_logits, _ = extract_features_logits(model, loader(args.id_val_root), args.device)
        if cache_train is not None:
            np.savez(cache_train, features=train_feats, logits=train_logits, labels=train_labels)
            np.savez(cache_idval, features=id_feats, logits=id_logits)
            print(f"[uni_ood] cached features ({cache_train.name}, {cache_idval.name})")

    print(f"[uni_ood] extracting OOD features...")
    ood_feats, ood_logits, _ = extract_features_logits(model, loader(args.ood_root), args.device)

    # Pull classifier W,b — used by ViM and to double-check logit consistency
    W = model.fc.weight.detach().float().cpu().numpy()  # [C, D]
    b = model.fc.bias.detach().float().cpu().numpy() if model.fc.bias is not None else np.zeros(num_classes)

    metrics = {}
    npy_dir = out / "npy"; npy_dir.mkdir(exist_ok=True)

    # (All ood_eval primitives accept numpy arrays and return numpy arrays.
    #  extract_features_logits already returns numpy, so no wrapping is needed.)

    # ---- Logit-space scorers ----
    # Energy = -logsumexp(logits); higher = more OOD (matches ood_eval.py sign)
    def _logsumexp_np(z):
        m = z.max(axis=1, keepdims=True)
        return np.log(np.exp(z - m).sum(axis=1)) + m.squeeze(axis=1)
    id_energy  = -_logsumexp_np(id_logits)
    ood_energy = -_logsumexp_np(ood_logits)
    metrics["auroc_Energy"] = compute_auroc(id_energy, ood_energy)
    metrics["fpr95_Energy"] = compute_fpr_at_tpr(id_energy, ood_energy, 0.95)
    np.save(npy_dir / "id_energy.npy", id_energy); np.save(npy_dir / "ood_energy.npy", ood_energy)

    # Softmax (1 - max p); higher = more OOD
    def _softmax_np(z):
        z = z - z.max(axis=1, keepdims=True); e = np.exp(z); return e / e.sum(axis=1, keepdims=True)
    id_softmax  = 1.0 - _softmax_np(id_logits).max(axis=1)
    ood_softmax = 1.0 - _softmax_np(ood_logits).max(axis=1)
    metrics["auroc_Softmax"] = compute_auroc(id_softmax, ood_softmax)
    metrics["fpr95_Softmax"] = compute_fpr_at_tpr(id_softmax, ood_softmax, 0.95)

    # ReAct (Sun et al. NeurIPS 2021): clip features at 90th-percentile of
    # train activations, recompute logits via the trained head's W,b, then
    # apply Energy. Mirrors the RN-18 ood_eval.py recipe.
    react_thresh = float(np.percentile(train_feats, 90))
    print(f"[uni_ood] ReAct threshold (p90 of train features): {react_thresh:.4f}")
    def _react_logits(feats):
        clipped = np.clip(feats, a_min=None, a_max=react_thresh)
        return clipped @ W.T + b
    id_react_logits  = _react_logits(id_feats)
    ood_react_logits = _react_logits(ood_feats)
    id_react_energy  = -_logsumexp_np(id_react_logits)
    ood_react_energy = -_logsumexp_np(ood_react_logits)
    metrics["auroc_ReAct_+_Energy"] = compute_auroc(id_react_energy, ood_react_energy)
    metrics["fpr95_ReAct_+_Energy"] = compute_fpr_at_tpr(id_react_energy, ood_react_energy, 0.95)

    # Temperature-scaled Energy: grid search T over the standard set, pick
    # the T that maximises AUROC on the OOD evaluation set. Oracle / upper-bound
    # scorer (test-set tuned) — matches the RN-18 pipeline's behaviour and is
    # disclosed as such in §4.4 / Chapter 9 prose.
    _TEMPS = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0)
    best_T_e, best_auroc_e = 1.0, 0.0
    for T in _TEMPS:
        id_te  = -T * _logsumexp_np(id_logits  / T)
        ood_te = -T * _logsumexp_np(ood_logits / T)
        a = compute_auroc(id_te, ood_te)
        if a > best_auroc_e:
            best_auroc_e, best_T_e = a, T
    id_temp  = -best_T_e * _logsumexp_np(id_logits  / best_T_e)
    ood_temp = -best_T_e * _logsumexp_np(ood_logits / best_T_e)
    metrics[f"auroc_Temp_Energy_T{best_T_e}"] = compute_auroc(id_temp, ood_temp)
    metrics[f"fpr95_Temp_Energy_T{best_T_e}"] = compute_fpr_at_tpr(id_temp, ood_temp, 0.95)

    # ReAct + Temperature-scaled Energy: grid search T on the React-clipped
    # logits. Same oracle disclosure applies.
    best_T_re, best_auroc_re = 1.0, 0.0
    for T in _TEMPS:
        id_rte  = -T * _logsumexp_np(id_react_logits  / T)
        ood_rte = -T * _logsumexp_np(ood_react_logits / T)
        a = compute_auroc(id_rte, ood_rte)
        if a > best_auroc_re:
            best_auroc_re, best_T_re = a, T
    id_react_temp  = -best_T_re * _logsumexp_np(id_react_logits  / best_T_re)
    ood_react_temp = -best_T_re * _logsumexp_np(ood_react_logits / best_T_re)
    metrics[f"auroc_ReAct_+_Temp_T{best_T_re}"] = compute_auroc(id_react_temp, ood_react_temp)
    metrics[f"fpr95_ReAct_+_Temp_T{best_T_re}"] = compute_fpr_at_tpr(id_react_temp, ood_react_temp, 0.95)

    # GEN
    id_gen  = compute_gen_scores(id_logits,  gamma=args.gen_gamma)
    ood_gen = compute_gen_scores(ood_logits, gamma=args.gen_gamma)
    metrics[f"auroc_GEN_g{args.gen_gamma}"] = compute_auroc(id_gen, ood_gen)
    metrics[f"fpr95_GEN_g{args.gen_gamma}"] = compute_fpr_at_tpr(id_gen, ood_gen, 0.95)

    # ---- Feature-space scorers ----
    # KNN (L2-normalised features, k-NN distance); higher = more OOD
    id_knn  = compute_knn_scores(id_feats,  train_feats, k=args.knn_k)
    ood_knn = compute_knn_scores(ood_feats, train_feats, k=args.knn_k)
    metrics[f"auroc_KNN_k{args.knn_k}"] = compute_auroc(id_knn, ood_knn)
    metrics[f"fpr95_KNN_k{args.knn_k}"] = compute_fpr_at_tpr(id_knn, ood_knn, 0.95)
    np.save(npy_dir / "id_knn.npy", id_knn); np.save(npy_dir / "ood_knn.npy", ood_knn)

    # ViM (uses the TRAINED head W,b — thesis-critical)
    vim_params = fit_vim(train_feats, W, b, principal_dim=args.vim_dim)
    id_vim  = compute_vim_scores(id_feats,  id_logits,  vim_params)
    ood_vim = compute_vim_scores(ood_feats, ood_logits, vim_params)
    metrics[f"auroc_ViM_D_p{args.vim_dim}"] = compute_auroc(id_vim, ood_vim)
    metrics[f"fpr95_ViM_D_p{args.vim_dim}"] = compute_fpr_at_tpr(id_vim, ood_vim, 0.95)
    np.save(npy_dir / "id_vim.npy", id_vim); np.save(npy_dir / "ood_vim.npy", ood_vim)

    # Mahalanobis
    maha_params = fit_mahalanobis(train_feats, train_labels, num_classes,
                                  reg_lambda=args.maha_reg, l2_normalize=False)
    id_maha  = compute_mahalanobis_scores(id_feats,  maha_params)
    ood_maha = compute_mahalanobis_scores(ood_feats, maha_params)
    metrics["auroc_Mahalanobis"] = compute_auroc(id_maha, ood_maha)
    metrics["fpr95_Mahalanobis"] = compute_fpr_at_tpr(id_maha, ood_maha, 0.95)

    # Mahalanobis++ (L2-normalised features)
    maha_pp_params = fit_mahalanobis(train_feats, train_labels, num_classes,
                                     reg_lambda=args.maha_reg, l2_normalize=True)
    id_maha_pp  = compute_mahalanobis_scores(id_feats,  maha_pp_params)
    ood_maha_pp = compute_mahalanobis_scores(ood_feats, maha_pp_params)
    metrics["auroc_Mahalanobis++"] = compute_auroc(id_maha_pp, ood_maha_pp)
    metrics["fpr95_Mahalanobis++"] = compute_fpr_at_tpr(id_maha_pp, ood_maha_pp, 0.95)

    # NNGuide (canonical: bank pre-scaled by train logsumexp confidence)
    id_nng  = compute_nnguide_scores(id_feats,  id_logits,
                                      train_feats, train_logits, k=args.nnguide_k)
    ood_nng = compute_nnguide_scores(ood_feats, ood_logits,
                                      train_feats, train_logits, k=args.nnguide_k)
    metrics[f"auroc_NNGuide_k{args.nnguide_k}"] = compute_auroc(id_nng, ood_nng)
    metrics[f"fpr95_NNGuide_k{args.nnguide_k}"] = compute_fpr_at_tpr(id_nng, ood_nng, 0.95)

    # Persist metadata + metrics
    out_blob = {
        "checkpoint": args.checkpoint,
        "train_root": args.train_root,
        "id_val_root": args.id_val_root,
        "ood_root": args.ood_root,
        "n_train": int(train_feats.shape[0]),
        "n_id_val": int(id_feats.shape[0]),
        "n_ood": int(ood_feats.shape[0]),
        "feature_dim": int(train_feats.shape[1]),
        "num_classes": num_classes,
        "classes": classes,
        "knn_k": args.knn_k,
        "vim_dim": args.vim_dim,
        "nnguide_k": args.nnguide_k,
        "gen_gamma": args.gen_gamma,
        "metrics": metrics,
    }
    with open(out / "ood_metrics.json", "w") as f:
        json.dump(out_blob, f, indent=2)

    print(f"\n[uni_ood] wrote {out/'ood_metrics.json'}")
    for k, v in metrics.items():
        print(f"  {k:28s}  {v:.4f}")


if __name__ == "__main__":
    main()

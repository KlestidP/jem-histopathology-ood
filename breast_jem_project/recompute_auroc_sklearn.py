"""Recompute AUROC from saved id_*.npy / ood_*.npy files using sklearn.

Addresses the tie-handling bug in the earlier hand-rolled AUROC implementation:
`np.argsort(-scores)` with the default quicksort is not stable under ties,
so heavy-tie score distributions (e.g. JEM's logit-compressed energies) could
give non-deterministic AUROCs. sklearn's roc_auc_score uses Mann-Whitney U
with midpoint tie correction and is the ground truth.

Usage:
    python recompute_auroc_sklearn.py \\
        --run-glob 'runs_nct9_*/**/ood_metrics.json' \\
        --out summary/auroc_sklearn_diff.csv

For each discovered ood_metrics.json, we look for id_{energy,knn,vim}.npy and
ood_{energy,knn,vim}.npy in the same directory, recompute AUROC with sklearn,
and emit (path, metric, old_auroc_from_json, new_auroc_sklearn, diff) rows.

No changes to the original JSONs — this is a diff, not a rewrite. A
post-processing step can use the CSV to decide which cells to refresh.
"""
from __future__ import annotations

import argparse
import csv
import json
from glob import glob
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


# Maps from .npy score kind to the JSON key the old pipeline wrote for its AUROC.
# Some JSON keys embed auto-tuned temperature in the name (auroc_Temp_Energy_T5.0 etc.);
# we only diff the keys that don't depend on a per-cell-tuned scalar.
SCORE_KINDS = [
    ("energy", "auroc_Energy"),
    ("knn",    lambda k: k.startswith("auroc_KNN_k")),
    ("vim",    lambda k: k.startswith("auroc_ViM_D_p")),
]


def find_auroc_key(metrics: dict, matcher):
    if callable(matcher):
        for k in metrics:
            if matcher(k):
                return k
        return None
    return matcher if matcher in metrics else None


def recompute_one(id_path: Path, ood_path: Path) -> float:
    id_scores = np.load(id_path).astype(float).ravel()
    ood_scores = np.load(ood_path).astype(float).ravel()
    labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])
    return float(roc_auc_score(labels, scores))


def main():
    ap = argparse.ArgumentParser(description="Recompute OOD AUROC via sklearn.")
    ap.add_argument("--run-glob", type=str, required=True,
                    help="Glob matching ood_metrics.json paths (e.g. 'runs_nct9_*/**/ood_metrics.json').")
    ap.add_argument("--out", type=str, default="summary/auroc_sklearn_diff.csv",
                    help="Output CSV path.")
    ap.add_argument("--recursive", action="store_true", default=True,
                    help="Use recursive globbing (default: yes).")
    args = ap.parse_args()

    paths = sorted(set(glob(args.run_glob, recursive=args.recursive)))
    if not paths:
        print(f"No files matched: {args.run_glob}")
        return

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    max_abs_diff = 0.0
    n_cells = 0

    for metrics_path_s in paths:
        metrics_path = Path(metrics_path_s)
        run_dir = metrics_path.parent
        try:
            with open(metrics_path) as f:
                metrics = json.load(f)
        except Exception as e:
            print(f"  [skip] cannot read {metrics_path}: {e}")
            continue

        for kind, matcher in SCORE_KINDS:
            id_npy  = run_dir / f"id_{kind}.npy"
            ood_npy = run_dir / f"ood_{kind}.npy"
            if not (id_npy.exists() and ood_npy.exists()):
                continue
            json_key = find_auroc_key(metrics, matcher)
            if json_key is None:
                continue
            try:
                new_auroc = recompute_one(id_npy, ood_npy)
            except Exception as e:
                print(f"  [err] {run_dir}/{kind}: {e}")
                continue
            old_auroc = float(metrics[json_key])
            diff = new_auroc - old_auroc
            max_abs_diff = max(max_abs_diff, abs(diff))
            n_cells += 1
            rows.append({
                "run_dir": str(run_dir),
                "kind":    kind,
                "json_key": json_key,
                "old_auroc": round(old_auroc, 6),
                "new_auroc_sklearn": round(new_auroc, 6),
                "diff":     round(diff, 6),
                "abs_diff": round(abs(diff), 6),
            })

    rows.sort(key=lambda r: -r["abs_diff"])
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_dir", "kind", "json_key",
                                          "old_auroc", "new_auroc_sklearn",
                                          "diff", "abs_diff"])
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {out_path} ({n_cells} cells)")
    print(f"Max |Δ AUROC|: {max_abs_diff:.6f}")
    print("\nTop-10 largest |Δ|:")
    for r in rows[:10]:
        print(f"  |Δ|={r['abs_diff']:.5f}  {r['kind']:6s}  old={r['old_auroc']:.5f}  "
              f"new={r['new_auroc_sklearn']:.5f}  {r['run_dir']}")


if __name__ == "__main__":
    main()

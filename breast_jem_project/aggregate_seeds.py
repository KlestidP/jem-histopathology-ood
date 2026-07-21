"""
Aggregate evaluation results across multiple seeds for the same method.

Usage:
    python aggregate_seeds.py --run-dirs runs/method_seed1 runs/method_seed2 ... --output summary/method/

Or, auto-discover all timestamped subdirs under a parent:
    python aggregate_seeds.py --parent-dir runs_improved_seed_sweep --output summary/jem_improved/

Produces:
    summary.json        — mean ± std for all metrics, 95% CI
    summary.csv         — same in CSV (one row per metric)
    thesis_table.txt    — LaTeX-ready table row

For comparing two methods:
    python aggregate_seeds.py \
        --parent-dir runs_improved_seed_sweep \
        --compare-dir runs_improved_baseline_sweep \
        --output summary/comparison/

    Adds Wilcoxon signed-rank p-values for every metric.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np


def find_metrics_files(parent_dir: str, split: str = "val"):
    """Find all eval_{split}/metrics.json files under timestamped subdirs."""
    pattern = os.path.join(parent_dir, "*", f"eval_{split}", "metrics.json")
    paths = sorted(glob.glob(pattern))
    if not paths:
        # Try one level deeper
        pattern = os.path.join(parent_dir, "*", "*", f"eval_{split}", "metrics.json")
        paths = sorted(glob.glob(pattern))
    return paths


def load_metrics(paths: list):
    """Load metrics from a list of metrics.json paths."""
    all_metrics = []
    for p in paths:
        with open(p) as f:
            all_metrics.append(json.load(f))
    return all_metrics


SCALAR_KEYS = [
    "accuracy", "balanced_accuracy", "sensitivity", "specificity",
    "precision", "recall", "f1_macro", "roc_auc", "pr_auc",
    "ece", "brier_score", "mean_energy",
    # temperature scaling
    "temperature", "ece_after_tempscaling", "brier_after_tempscaling",
    # multiclass
    "macro_precision", "macro_recall", "macro_f1",
    "weighted_f1", "weighted_precision", "weighted_recall",
    "cohens_kappa", "top2_accuracy",
]


def aggregate(metrics_list: list):
    """Compute mean, std, 95% CI for each scalar metric."""
    n = len(metrics_list)
    results = {"n_seeds": n}

    for key in SCALAR_KEYS:
        values = [m[key] for m in metrics_list if key in m]
        if not values:
            continue
        arr = np.array(values)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if n > 1 else 0.0
        # Use t-distribution for CI (critical for small n; z=1.96 underestimates at n=5)
        from scipy import stats as sp_stats
        t_crit = sp_stats.t.ppf(0.975, n - 1) if n > 1 else 0.0
        ci95 = t_crit * std / np.sqrt(n) if n > 1 else 0.0

        results[key] = {
            "mean": mean,
            "std": std,
            "ci95": ci95,
            "min": float(arr.min()),
            "max": float(arr.max()),
            "values": arr.tolist(),
        }

    return results


def wilcoxon_test(values_a: list, values_b: list):
    """Wilcoxon signed-rank test (non-parametric paired test).

    Returns p-value. Uses a simple implementation to avoid scipy dependency.
    If scipy is available, uses that. Otherwise returns NaN.
    """
    try:
        from scipy.stats import wilcoxon
        if len(values_a) < 5:
            # Too few samples for reliable test
            return float("nan")
        stat, p = wilcoxon(values_a, values_b, alternative="two-sided")
        return float(p)
    except ImportError:
        print("  [warn] scipy not installed — skipping Wilcoxon test")
        return float("nan")


def compare_methods(agg_a: dict, agg_b: dict, name_a: str, name_b: str):
    """Compare two aggregated results, compute p-values."""
    comparison = {"method_a": name_a, "method_b": name_b}

    for key in SCALAR_KEYS:
        if key not in agg_a or key not in agg_b:
            continue
        va = agg_a[key]["values"]
        vb = agg_b[key]["values"]

        # Need same number of seeds for paired test
        n = min(len(va), len(vb))
        if n < 3:
            continue

        p_val = wilcoxon_test(va[:n], vb[:n])
        delta = agg_a[key]["mean"] - agg_b[key]["mean"]

        comparison[key] = {
            f"{name_a}_mean": agg_a[key]["mean"],
            f"{name_b}_mean": agg_b[key]["mean"],
            "delta": delta,
            "p_value": p_val,
            "significant_005": p_val < 0.05 if not np.isnan(p_val) else False,
        }

    return comparison


def format_latex_row(name: str, agg: dict, keys=None):
    """Format a LaTeX table row. Auto-detects binary vs multiclass layout."""
    if keys is None:
        # Auto-detect: if multiclass keys present, use multiclass layout
        if "macro_f1" in agg:
            keys = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
                    "roc_auc", "cohens_kappa", "ece", "brier_score"]
        else:
            keys = ["accuracy", "balanced_accuracy", "sensitivity", "specificity",
                    "f1_macro", "roc_auc", "pr_auc", "ece", "brier_score"]

    parts = [name]
    for k in keys:
        if k in agg:
            m = agg[k]["mean"]
            s = agg[k]["std"]
            parts.append(f"{m:.3f}$\\pm${s:.3f}")
        else:
            parts.append("--")

    return " & ".join(parts) + " \\\\"


def main():
    parser = argparse.ArgumentParser(description="Aggregate evaluation results across seeds")
    parser.add_argument("--parent-dir", type=str, default=None,
                        help="Parent directory containing timestamped run subdirs")
    parser.add_argument("--run-dirs", nargs="+", default=None,
                        help="Explicit list of run directories (each containing eval_val/metrics.json)")
    parser.add_argument("--compare-dir", type=str, default=None,
                        help="Second method's parent dir for comparison")
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--output", type=str, required=True, help="Output directory")
    parser.add_argument("--name", type=str, default="method_a", help="Method name for display")
    parser.add_argument("--compare-name", type=str, default="method_b", help="Comparison method name")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Find metrics files for method A
    if args.run_dirs:
        paths_a = []
        for d in args.run_dirs:
            p = os.path.join(d, f"eval_{args.split}", "metrics.json")
            if os.path.exists(p):
                paths_a.append(p)
    elif args.parent_dir:
        paths_a = find_metrics_files(args.parent_dir, args.split)
    else:
        print("Error: provide --parent-dir or --run-dirs")
        sys.exit(1)

    if not paths_a:
        print(f"No metrics.json files found. Run evaluate_model.py on each seed first.")
        print(f"  Looked in: {args.parent_dir or args.run_dirs}")
        sys.exit(1)

    print(f"Found {len(paths_a)} seed results for {args.name}")
    for p in paths_a:
        print(f"  {p}")

    metrics_a = load_metrics(paths_a)
    agg_a = aggregate(metrics_a)

    # Save aggregation
    with open(os.path.join(args.output, "summary.json"), "w") as f:
        json.dump(agg_a, f, indent=2)

    # CSV summary
    import csv
    with open(os.path.join(args.output, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "mean", "std", "ci95", "min", "max", "n_seeds"])
        for key in SCALAR_KEYS:
            if key in agg_a:
                d = agg_a[key]
                w.writerow([key, f"{d['mean']:.4f}", f"{d['std']:.4f}",
                           f"{d['ci95']:.4f}", f"{d['min']:.4f}", f"{d['max']:.4f}",
                           len(d["values"])])

    # LaTeX row
    latex = format_latex_row(args.name, agg_a)
    with open(os.path.join(args.output, "thesis_table.txt"), "w") as f:
        if "macro_f1" in agg_a:
            f.write("% Columns: Method & Acc & Bal.Acc & MacroF1 & WeightedF1 & ROC-AUC & Kappa & ECE & Brier\n")
        else:
            f.write("% Columns: Method & Acc & Bal.Acc & Sens & Spec & F1 & ROC-AUC & PR-AUC & ECE & Brier\n")
        f.write(latex + "\n")

    # Print summary
    print(f"\n{'='*60}")
    print(f"AGGREGATED RESULTS: {args.name} ({agg_a['n_seeds']} seeds)")
    print(f"{'='*60}")
    for key in SCALAR_KEYS:
        if key in agg_a:
            d = agg_a[key]
            print(f"  {key:25s}: {d['mean']:.4f} +/- {d['std']:.4f}  (95% CI: +/-{d['ci95']:.4f})")
    print(f"{'='*60}")

    # Comparison
    if args.compare_dir:
        paths_b = find_metrics_files(args.compare_dir, args.split)
        if not paths_b:
            print(f"\nNo metrics found for comparison in {args.compare_dir}")
        else:
            print(f"\nFound {len(paths_b)} seed results for {args.compare_name}")
            metrics_b = load_metrics(paths_b)
            agg_b = aggregate(metrics_b)

            comp = compare_methods(agg_a, agg_b, args.name, args.compare_name)
            with open(os.path.join(args.output, "comparison.json"), "w") as f:
                json.dump(comp, f, indent=2)

            print(f"\n{'='*60}")
            print(f"COMPARISON: {args.name} vs {args.compare_name}")
            print(f"{'='*60}")
            print(f"{'Metric':25s} {'A mean':>8s} {'B mean':>8s} {'Delta':>8s} {'p-value':>8s} {'Sig?':>5s}")
            print("-" * 60)
            for key in SCALAR_KEYS:
                if key in comp and isinstance(comp[key], dict):
                    d = comp[key]
                    sig = "*" if d.get("significant_005", False) else ""
                    p_str = f"{d['p_value']:.4f}" if not np.isnan(d["p_value"]) else "n/a"
                    print(f"  {key:23s} {d[f'{args.name}_mean']:8.4f} {d[f'{args.compare_name}_mean']:8.4f} "
                          f"{d['delta']:+8.4f} {p_str:>8s} {sig:>5s}")

            # LaTeX comparison table
            latex_b = format_latex_row(args.compare_name, agg_b)
            with open(os.path.join(args.output, "thesis_table.txt"), "a") as f:
                f.write(latex_b + "\n")

    print(f"\nOutputs saved to: {args.output}/")


if __name__ == "__main__":
    main()

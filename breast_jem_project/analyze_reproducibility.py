"""
Reproducibility analysis — box plots, per-sample agreement, hard image identification.

Directly addresses Research Gap #3: "Reproducibility concerns."

Usage:
    python analyze_reproducibility.py \
        --run-dirs runs_phase2_jem_classic/20260318_225259 \
                   runs_phase2_jem_classic/20260318_231614 \
                   runs_phase2_jem_classic/20260318_235139 \
                   runs_phase2_jem_classic/20260319_001545 \
                   runs_phase2_jem_classic/20260319_003635 \
        --name "Classic JEM" \
        --output plots/reproducibility_jem
"""

import argparse
import csv
import json
import os
import numpy as np


def load_predictions(run_dir, split="val"):
    """Load predictions.csv from a run's eval directory."""
    pred_path = os.path.join(run_dir, f"eval_{split}", "predictions.csv")
    if not os.path.exists(pred_path):
        return None
    rows = []
    with open(pred_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def load_metrics(run_dir, split="val"):
    """Load metrics.json from a run's eval directory."""
    path = os.path.join(run_dir, f"eval_{split}", "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--name", type=str, default="Method")
    parser.add_argument("--compare-dirs", nargs="*", default=[])
    parser.add_argument("--compare-name", type=str, default="Comparison")
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load predictions from all seeds
    all_preds = []
    all_metrics = []
    for d in args.run_dirs:
        preds = load_predictions(d)
        metrics = load_metrics(d)
        if preds is not None:
            all_preds.append(preds)
        if metrics is not None:
            all_metrics.append(metrics)

    print(f"Loaded {len(all_preds)} seed predictions for '{args.name}'")

    if len(all_preds) == 0:
        print("No predictions found. Run evaluate_model.py first.")
        return

    n_samples = len(all_preds[0])
    n_seeds = len(all_preds)

    # Per-sample agreement: how many seeds classify each sample correctly?
    correct_counts = np.zeros(n_samples, dtype=int)
    true_labels = []
    for i in range(n_samples):
        true_labels.append(int(all_preds[0][i]["true_label"]))
        for seed_preds in all_preds:
            if int(seed_preds[i]["correct"]) == 1:
                correct_counts[i] += 1

    true_labels = np.array(true_labels)

    # Agreement histogram
    agreement_dist = {}
    for k in range(n_seeds + 1):
        agreement_dist[k] = int((correct_counts == k).sum())

    print(f"\nPer-sample agreement ({n_seeds} seeds):")
    for k in range(n_seeds + 1):
        pct = agreement_dist[k] / n_samples * 100
        print(f"  {k}/{n_seeds} seeds correct: {agreement_dist[k]:4d} samples ({pct:.1f}%)")

    # Hard images: misclassified by all seeds
    hard_mask = correct_counts == 0
    n_hard = hard_mask.sum()
    print(f"\nHard images (0/{n_seeds} correct): {n_hard}")
    if n_hard > 0:
        hard_labels = true_labels[hard_mask]
        for c in np.unique(true_labels):
            class_name = all_preds[0][0].get("true_class", str(c))
            # Get class name from first hard image of this class
            for i in np.where(hard_mask)[0]:
                if true_labels[i] == c:
                    class_name = all_preds[0][i]["true_class"]
                    break
            n_class = (hard_labels == c).sum()
            print(f"  {class_name}: {n_class} hard images")

    # Easy images: correct by all seeds
    easy_mask = correct_counts == n_seeds
    n_easy = easy_mask.sum()
    print(f"\nEasy images ({n_seeds}/{n_seeds} correct): {n_easy} ({n_easy/n_samples*100:.1f}%)")

    # Uncertain images: disagreement (not all correct, not all wrong)
    uncertain_mask = (correct_counts > 0) & (correct_counts < n_seeds)
    n_uncertain = uncertain_mask.sum()
    print(f"Uncertain images (disagreement): {n_uncertain} ({n_uncertain/n_samples*100:.1f}%)")

    # Save per-sample analysis
    with open(os.path.join(args.output, "per_sample_agreement.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "true_label", "true_class", "seeds_correct", "agreement_ratio"])
        for i in range(n_samples):
            w.writerow([
                i,
                true_labels[i],
                all_preds[0][i]["true_class"],
                correct_counts[i],
                f"{correct_counts[i]/n_seeds:.2f}",
            ])

    # Collect per-seed metrics for box plots
    metric_keys = ["accuracy", "balanced_accuracy", "sensitivity", "specificity",
                   "roc_auc", "ece", "brier_score",
                   "macro_precision", "macro_recall", "macro_f1",
                   "weighted_f1", "cohens_kappa", "top2_accuracy"]
    seed_metrics = {k: [] for k in metric_keys}
    for m in all_metrics:
        for k in metric_keys:
            if k in m:
                seed_metrics[k].append(m[k])

    # Comparison group
    comp_metrics_list = []
    if args.compare_dirs:
        for d in args.compare_dirs:
            m = load_metrics(d)
            if m:
                comp_metrics_list.append(m)
        print(f"\nLoaded {len(comp_metrics_list)} seed metrics for '{args.compare_name}'")

    comp_seed_metrics = {k: [] for k in metric_keys}
    for m in comp_metrics_list:
        for k in metric_keys:
            if k in m:
                comp_seed_metrics[k].append(m[k])

    # Save summary
    summary = {
        "name": args.name,
        "n_seeds": n_seeds,
        "n_samples": n_samples,
        "agreement_distribution": agreement_dist,
        "n_hard": int(n_hard),
        "n_easy": int(n_easy),
        "n_uncertain": int(n_uncertain),
        "seed_metrics": {k: {"mean": float(np.mean(v)), "std": float(np.std(v)),
                             "values": v} for k, v in seed_metrics.items() if v},
    }
    with open(os.path.join(args.output, "reproducibility_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Plots
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plots")
        return

    # --- Plot 1: Agreement histogram ---
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    bins = list(range(n_seeds + 1))
    counts = [agreement_dist[k] for k in bins]
    colors_bar = ["#d62728" if k == 0 else "#2ca02c" if k == n_seeds else "#ff7f0e" for k in bins]
    ax.bar(bins, counts, color=colors_bar, edgecolor="black", linewidth=0.5)
    ax.set_xlabel(f"Seeds correct (out of {n_seeds})")
    ax.set_ylabel("Number of samples")
    ax.set_title(f"Per-Sample Agreement — {args.name}")
    ax.set_xticks(bins)
    for i, (b, c) in enumerate(zip(bins, counts)):
        ax.text(b, c + n_samples * 0.01, str(c), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.output, "agreement_histogram.png"), dpi=150)
    plt.close(fig)
    print(f"\n  Saved agreement_histogram.png")

    # --- Plot 2: Box plots of key metrics ---
    plot_keys = [k for k in metric_keys if seed_metrics[k]]
    if plot_keys:
        fig, axes = plt.subplots(1, len(plot_keys), figsize=(3 * len(plot_keys), 5))
        if len(plot_keys) == 1:
            axes = [axes]
        for i, k in enumerate(plot_keys):
            data = [seed_metrics[k]]
            labels = [args.name]
            if comp_seed_metrics[k]:
                data.append(comp_seed_metrics[k])
                labels.append(args.compare_name)
            bp = axes[i].boxplot(data, labels=labels, patch_artist=True,
                                 widths=0.5)
            colors_box = ["#1f77b4", "#ff7f0e"]
            for j, patch in enumerate(bp["boxes"]):
                patch.set_facecolor(colors_box[j % len(colors_box)])
                patch.set_alpha(0.7)
            axes[i].set_title(k.replace("_", " ").title(), fontsize=10)
            axes[i].grid(True, alpha=0.3, axis="y")
        fig.suptitle(f"Metric Distribution Across Seeds", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(args.output, "metric_boxplots.png"), dpi=150)
        plt.close(fig)
        print(f"  Saved metric_boxplots.png")

    # --- Plot 3: Agreement by class ---
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    class_names = sorted(set(all_preds[0][i]["true_class"] for i in range(n_samples)))
    num_classes = len(class_names)
    width = 0.8 / num_classes
    for c_idx, c_name in enumerate(class_names):
        c_mask = np.array([all_preds[0][i]["true_class"] == c_name for i in range(n_samples)])
        c_counts = correct_counts[c_mask]
        hist, _ = np.histogram(c_counts, bins=np.arange(n_seeds + 2) - 0.5)
        offset = c_idx * width - (num_classes * width) / 2 + width / 2
        ax.bar(np.arange(n_seeds + 1) + offset,
               hist, width=width, label=c_name, alpha=0.7)
    ax.set_xlabel(f"Seeds correct (out of {n_seeds})")
    ax.set_ylabel("Number of samples")
    ax.set_title(f"Agreement by Class — {args.name}")
    ax.set_xticks(range(n_seeds + 1))
    if num_classes > 4:
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=45)
    else:
        ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(args.output, "agreement_by_class.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved agreement_by_class.png")

    print(f"\nAll outputs saved to: {args.output}/")


if __name__ == "__main__":
    main()

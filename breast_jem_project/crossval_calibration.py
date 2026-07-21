"""
Cross-validated calibration and threshold evaluation.

Fixes two methodological issues:
1. Isotonic/Platt/temp scaling evaluated on same data they were fit on → ECE=0.000 is a tautology
2. Optimal threshold (Youden's J) computed on same val set as reported → optimistic

This script performs 5-fold CV within the val set:
- For each fold, fit calibration/threshold on 4 folds, evaluate on the held-out fold
- Report mean +/- std of cross-validated ECE and threshold-adjusted balanced accuracy

Supports both binary (2-class) and multiclass (K-class) classification.

Usage:
    python crossval_calibration.py \
        --run-dirs runs_phase5_jem_classweights/20260323_174427 \
                   runs_phase5_jem_classweights/20260323_175737 \
                   ... \
        --name "JEM + Class Weights" \
        --output cv_calibration/jem_cw
"""

import argparse
import csv
import json
import os

import numpy as np


def load_predictions(run_dir, split="val", num_classes=2):
    """Load per-sample logits, probs, labels from predictions.csv and metrics.json.

    For binary (num_classes=2): returns probs as 1-D array of P(positive class).
    For multiclass (num_classes>2): returns probs as (N, K) array of all class probs.

    Returns:
        labels: (N,) int array of true labels
        probs: 1-D array (binary) or (N, K) array (multiclass)
        logits: 1-D array (binary) or (N, K) array (multiclass)
        pred_path: path to the predictions CSV
        detected_num_classes: number of prob_* columns found in the CSV header
    """
    pred_path = os.path.join(run_dir, f"eval_{split}", "predictions.csv")
    metrics_path = os.path.join(run_dir, f"eval_{split}", "metrics.json")

    if not os.path.exists(pred_path):
        return None, None, None, None, None

    labels = []
    rows = []

    with open(pred_path, "r") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        prob_cols = [k for k in fieldnames if k.startswith("prob_")]
        detected_num_classes = len(prob_cols)
        for row in reader:
            labels.append(int(row["true_label"]))
            rows.append(row)

    labels = np.array(labels)

    if num_classes == 2:
        # Binary path: extract P(positive class) exactly as before
        probs_pos = []
        for row in rows:
            row_prob_cols = [k for k in row.keys() if k.startswith("prob_")]
            if len(row_prob_cols) == 2:
                probs_pos.append(float(row[row_prob_cols[1]]))
            else:
                probs_pos.append(float(row.get("prob_malignant", 0.5)))
        probs_pos = np.array(probs_pos)

        # Log-odds from probabilities
        logits_pos = np.log(np.clip(probs_pos, 1e-7, 1 - 1e-7) /
                            np.clip(1 - probs_pos, 1e-7, 1 - 1e-7))

        return labels, probs_pos, logits_pos, pred_path, detected_num_classes
    else:
        # Multiclass path: load ALL probability columns into (N, K) array
        probs_matrix = np.zeros((len(labels), len(prob_cols)), dtype=np.float64)
        for i, row in enumerate(rows):
            for j, col in enumerate(prob_cols):
                probs_matrix[i, j] = float(row[col])

        # Convert probs to logits via log(probs) since raw logits are unavailable
        logits_matrix = np.log(np.clip(probs_matrix, 1e-7, 1.0))

        return labels, probs_matrix, logits_matrix, pred_path, detected_num_classes


def compute_ece(labels, probs, preds, n_bins=15, multiclass=False):
    """Expected Calibration Error.

    For binary (multiclass=False): confidence = max(p, 1-p), bins span [0.5, 1.0].
    For multiclass (multiclass=True): confidence = max(probs, axis=1), bins span [0, 1].
    """
    if multiclass:
        # Multiclass: confidence is max probability across all classes
        confidences = np.max(probs, axis=1)
        correct = (preds == labels).astype(float)
        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        # Binary: confidence = max(p, 1-p)
        confidences = np.maximum(probs, 1 - probs)
        correct = (preds == labels).astype(float)
        bin_boundaries = np.linspace(0.5, 1.0, n_bins + 1)

    ece = 0.0
    total = len(labels)
    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confidences[mask].mean()
        ece += mask.sum() * abs(bin_acc - bin_conf)
    return ece / total if total > 0 else 0.0


def compute_brier_binary(labels, probs_pos):
    """Brier score for binary classification."""
    return float(((probs_pos - labels) ** 2).mean())


def compute_brier_multiclass(labels, probs_matrix):
    """Brier score for multiclass classification.

    Brier = mean over samples of sum_k (p_k - y_k)^2
    where y_k is one-hot encoding of the true label.
    """
    n_samples, n_classes = probs_matrix.shape
    one_hot = np.zeros_like(probs_matrix)
    one_hot[np.arange(n_samples), labels] = 1.0
    return float(((probs_matrix - one_hot) ** 2).sum(axis=1).mean())


def _softmax(logits):
    """Numerically stable softmax over last axis."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def youden_threshold(labels, probs_pos):
    """Find threshold maximizing Youden's J = sensitivity + specificity - 1."""
    best_j = -1
    best_thresh = 0.5
    for t in np.arange(0.3, 0.98, 0.005):
        preds = (probs_pos >= t).astype(int)
        sens = (preds[labels == 1] == 1).mean() if (labels == 1).any() else 0
        spec = (preds[labels == 0] == 0).mean() if (labels == 0).any() else 0
        j = sens + spec - 1
        if j > best_j:
            best_j = j
            best_thresh = t
    return best_thresh


def balanced_accuracy(labels, preds, n_classes=2):
    recalls = []
    for c in range(n_classes):
        mask = labels == c
        if mask.sum() > 0:
            recalls.append((preds[mask] == c).mean())
    return np.mean(recalls)


def crossval_calibration(labels, probs, logits, n_folds=5, seed=42,
                         num_classes=2):
    """5-fold CV: fit calibration on 4 folds, evaluate on held-out fold.

    For binary (num_classes=2): probs/logits are 1-D arrays (P(positive class)).
    For multiclass (num_classes>2): probs/logits are (N, K) arrays.
    """
    multiclass = num_classes > 2

    rng = np.random.RandomState(seed)
    indices = np.arange(len(labels))
    rng.shuffle(indices)
    folds = np.array_split(indices, n_folds)

    results = {
        "raw": {"ece": [], "brier": [], "bal_acc": []},
        "temp_scaled": {"ece": [], "brier": []},
        "isotonic": {"ece": [], "brier": []},
        "platt": {"ece": [], "brier": []},
    }
    if not multiclass:
        results["threshold_opt"] = {"bal_acc": [], "thresh": [], "sens": [], "spec": []}

    for fold_idx in range(n_folds):
        test_idx = folds[fold_idx]
        train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fold_idx])

        train_labels = labels[train_idx]
        train_probs = probs[train_idx]
        train_logits = logits[train_idx]
        test_labels = labels[test_idx]
        test_probs = probs[test_idx]
        test_logits = logits[test_idx]

        if multiclass:
            _crossval_fold_multiclass(
                train_labels, train_probs, train_logits,
                test_labels, test_probs, test_logits,
                num_classes, results)
        else:
            _crossval_fold_binary(
                train_labels, train_probs, train_logits,
                test_labels, test_probs, test_logits,
                results)

    return results


def _crossval_fold_binary(train_labels, train_probs, train_logits,
                          test_labels, test_probs, test_logits, results):
    """Single CV fold for binary classification (original logic, unchanged)."""
    # Raw
    raw_preds = (test_probs >= 0.5).astype(int)
    raw_ece = compute_ece(test_labels, test_probs, raw_preds)
    raw_brier = compute_brier_binary(test_labels, test_probs)
    raw_bal = balanced_accuracy(test_labels, raw_preds)
    results["raw"]["ece"].append(raw_ece)
    results["raw"]["brier"].append(raw_brier)
    results["raw"]["bal_acc"].append(raw_bal)

    # Temperature scaling (fit on train fold)
    best_T = 1.0
    best_nll = float("inf")
    for T in np.concatenate([np.arange(0.1, 3.0, 0.05), np.arange(3.0, 10.0, 0.5)]):
        scaled = train_logits / T
        p = 1.0 / (1.0 + np.exp(-scaled))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        nll = -(train_labels * np.log(p) + (1 - train_labels) * np.log(1 - p)).mean()
        if nll < best_nll:
            best_nll = nll
            best_T = T

    ts_logits = test_logits / best_T
    ts_probs = 1.0 / (1.0 + np.exp(-ts_logits))
    ts_preds = (ts_probs >= 0.5).astype(int)
    ts_ece = compute_ece(test_labels, ts_probs, ts_preds)
    ts_brier = compute_brier_binary(test_labels, ts_probs)
    results["temp_scaled"]["ece"].append(ts_ece)
    results["temp_scaled"]["brier"].append(ts_brier)

    # Isotonic regression (fit on train fold, evaluate on test fold)
    try:
        from sklearn.isotonic import IsotonicRegression
        ir = IsotonicRegression(out_of_bounds="clip")
        ir.fit(train_probs, train_labels)
        ir_probs = ir.predict(test_probs)
        ir_preds = (ir_probs >= 0.5).astype(int)
        ir_ece = compute_ece(test_labels, ir_probs, ir_preds)
        ir_brier = compute_brier_binary(test_labels, ir_probs)
        results["isotonic"]["ece"].append(ir_ece)
        results["isotonic"]["brier"].append(ir_brier)
    except ImportError:
        pass

    # Platt scaling (fit on train fold)
    try:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
        lr.fit(train_logits.reshape(-1, 1), train_labels)
        platt_probs = lr.predict_proba(test_logits.reshape(-1, 1))[:, 1]
        platt_preds = (platt_probs >= 0.5).astype(int)
        platt_ece = compute_ece(test_labels, platt_probs, platt_preds)
        platt_brier = compute_brier_binary(test_labels, platt_probs)
        results["platt"]["ece"].append(platt_ece)
        results["platt"]["brier"].append(platt_brier)
    except ImportError:
        pass

    # Threshold optimization (fit on train fold, evaluate on test fold)
    opt_thresh = youden_threshold(train_labels, train_probs)
    thresh_preds = (test_probs >= opt_thresh).astype(int)
    thresh_bal = balanced_accuracy(test_labels, thresh_preds)
    thresh_sens = (thresh_preds[test_labels == 1] == 1).mean() if (test_labels == 1).any() else 0
    thresh_spec = (thresh_preds[test_labels == 0] == 0).mean() if (test_labels == 0).any() else 0
    results["threshold_opt"]["bal_acc"].append(thresh_bal)
    results["threshold_opt"]["thresh"].append(opt_thresh)
    results["threshold_opt"]["sens"].append(thresh_sens)
    results["threshold_opt"]["spec"].append(thresh_spec)


def _crossval_fold_multiclass(train_labels, train_probs, train_logits,
                              test_labels, test_probs, test_logits,
                              num_classes, results):
    """Single CV fold for multiclass classification."""
    # Raw
    raw_preds = np.argmax(test_probs, axis=1)
    raw_ece = compute_ece(test_labels, test_probs, raw_preds, multiclass=True)
    raw_brier = compute_brier_multiclass(test_labels, test_probs)
    raw_bal = balanced_accuracy(test_labels, raw_preds, n_classes=num_classes)
    results["raw"]["ece"].append(raw_ece)
    results["raw"]["brier"].append(raw_brier)
    results["raw"]["bal_acc"].append(raw_bal)

    # Temperature scaling: grid search T minimizing softmax NLL on train fold
    best_T = 1.0
    best_nll = float("inf")
    for T in np.concatenate([np.arange(0.1, 3.0, 0.05), np.arange(3.0, 10.0, 0.5)]):
        scaled_logits = train_logits / T
        scaled_probs = _softmax(scaled_logits)
        scaled_probs = np.clip(scaled_probs, 1e-7, 1.0)
        # NLL = -log(p[correct class]).mean()
        nll = -np.log(scaled_probs[np.arange(len(train_labels)), train_labels]).mean()
        if nll < best_nll:
            best_nll = nll
            best_T = T

    ts_logits = test_logits / best_T
    ts_probs = _softmax(ts_logits)
    ts_preds = np.argmax(ts_probs, axis=1)
    ts_ece = compute_ece(test_labels, ts_probs, ts_preds, multiclass=True)
    ts_brier = compute_brier_multiclass(test_labels, ts_probs)
    results["temp_scaled"]["ece"].append(ts_ece)
    results["temp_scaled"]["brier"].append(ts_brier)

    # Isotonic regression: one-vs-rest calibration per class
    try:
        from sklearn.isotonic import IsotonicRegression
        ir_probs = np.zeros_like(test_probs)
        for c in range(num_classes):
            ir = IsotonicRegression(out_of_bounds="clip")
            binary_labels = (train_labels == c).astype(float)
            ir.fit(train_probs[:, c], binary_labels)
            ir_probs[:, c] = ir.predict(test_probs[:, c])
        # Re-normalize so rows sum to 1
        row_sums = ir_probs.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        ir_probs = ir_probs / row_sums

        ir_preds = np.argmax(ir_probs, axis=1)
        ir_ece = compute_ece(test_labels, ir_probs, ir_preds, multiclass=True)
        ir_brier = compute_brier_multiclass(test_labels, ir_probs)
        results["isotonic"]["ece"].append(ir_ece)
        results["isotonic"]["brier"].append(ir_brier)
    except ImportError:
        pass

    # Platt scaling: multiclass logistic regression on logits
    try:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
        lr.fit(train_logits, train_labels)
        platt_probs = lr.predict_proba(test_logits)
        platt_preds = np.argmax(platt_probs, axis=1)
        platt_ece = compute_ece(test_labels, platt_probs, platt_preds, multiclass=True)
        platt_brier = compute_brier_multiclass(test_labels, platt_probs)
        results["platt"]["ece"].append(platt_ece)
        results["platt"]["brier"].append(platt_brier)
    except ImportError:
        pass

    # Youden's J threshold optimization: skip for multiclass (binary-only concept)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dirs", nargs="+", required=True,
                        help="Run directories containing eval_val/predictions.csv")
    parser.add_argument("--name", type=str, default="Method")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    all_cv_results = []
    detected_nc = None

    for run_dir in args.run_dirs:
        # Auto-detect num_classes from first successful run
        if detected_nc is None:
            # First pass: load binary just to read the header and detect class count
            _, _, _, _, detected_nc = load_predictions(run_dir, num_classes=2)
            if detected_nc is None:
                print(f"  Skipping {run_dir} (no predictions.csv)")
                continue
            print(f"  Auto-detected {detected_nc} classes from predictions CSV header")

        num_classes = detected_nc
        labels, probs, logits, path, _ = load_predictions(
            run_dir, num_classes=num_classes)
        if labels is None:
            print(f"  Skipping {run_dir} (no predictions.csv)")
            continue

        print(f"  Processing {run_dir} ({len(labels)} samples, {num_classes} classes)")
        cv = crossval_calibration(labels, probs, logits, n_folds=args.n_folds,
                                  num_classes=num_classes)
        all_cv_results.append(cv)

    if not all_cv_results:
        print("No results to aggregate.")
        return

    num_classes = detected_nc
    multiclass = num_classes > 2

    # Aggregate across seeds: for each seed, take the mean of CV folds,
    # then report mean +/- std across seeds
    print(f"\n{'='*65}")
    print(f"CROSS-VALIDATED CALIBRATION: {args.name} ({len(all_cv_results)} seeds, {args.n_folds}-fold CV)")
    print(f"{'='*65}")

    summary = {}
    summary["num_classes"] = num_classes

    for method in ["raw", "temp_scaled", "isotonic", "platt"]:
        for metric in ["ece", "brier"]:
            key = f"{method}_{metric}"
            seed_means = []
            for cv in all_cv_results:
                if cv[method][metric]:
                    seed_means.append(np.mean(cv[method][metric]))
            if seed_means:
                arr = np.array(seed_means)
                m = float(arr.mean())
                s = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                summary[key] = {"mean": round(m, 4), "std": round(s, 4), "values": [round(v, 4) for v in arr.tolist()]}
                print(f"  {key:30s}: {m:.4f} +/- {s:.4f}")

    # Threshold optimization (binary only)
    if not multiclass:
        for metric in ["bal_acc", "sens", "spec", "thresh"]:
            key = f"threshold_{metric}"
            seed_means = []
            for cv in all_cv_results:
                if cv["threshold_opt"][metric]:
                    seed_means.append(np.mean(cv["threshold_opt"][metric]))
            if seed_means:
                arr = np.array(seed_means)
                m = float(arr.mean())
                s = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                summary[key] = {"mean": round(m, 4), "std": round(s, 4), "values": [round(v, 4) for v in arr.tolist()]}
                print(f"  {key:30s}: {m:.4f} +/- {s:.4f}")

    # Raw balanced accuracy for reference
    key = "raw_bal_acc"
    seed_means = []
    for cv in all_cv_results:
        if cv["raw"]["bal_acc"]:
            seed_means.append(np.mean(cv["raw"]["bal_acc"]))
    if seed_means:
        arr = np.array(seed_means)
        m = float(arr.mean())
        s = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        summary[key] = {"mean": round(m, 4), "std": round(s, 4)}
        print(f"  {key:30s}: {m:.4f} +/- {s:.4f}")

    print(f"{'='*65}")

    with open(os.path.join(args.output, "cv_calibration.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nOutputs saved to: {args.output}/")


if __name__ == "__main__":
    main()

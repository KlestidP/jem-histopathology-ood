"""Aggregate corrupted-OOD evaluation results across model families and seeds.

Walks the three model family parent dirs, reads every
`ood_corrupted_<corruption>/ood_metrics.json` produced by ood_eval.py,
groups by (family, corruption), computes mean +/- std across seeds for
each scoring method, and prints:
  1. One markdown table per scoring method
  2. A "best method per cell" summary table
  3. A CSV dump of all per-seed cells for downstream analysis

For the JEM family, an explicit (seed -> timestamp) mapping is used to
avoid double-counting duplicate runs from the same seed. For the
baseline families, all subdirectories with a best_model.pt are used and
seeds are read from each run's args.json.
"""
import csv
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

PROJ = Path("/home/jovyan/work/jem_8class/breast_jem_project")

# ---------------- Family definitions ----------------
FAMILIES = {
    "JEM (lambda=0.001)": {
        "parent": PROJ / "runs_nct9_jem_lambda001",
        # Explicit seed -> timestamp mapping. JEM has duplicate runs for some
        # seeds; we pick one canonical run per seed (matches the launch script).
        "explicit_seeds": {
            1: "20260405_013941",
            2: "20260405_100630",
            3: "20260405_175007",
            4: "20260405_233956",
            5: "20260406_085213",
        },
    },
    "Baseline+SN": {
        "parent": PROJ / "runs_nct9_baseline_sn",
        "explicit_seeds": None,  # walk all subdirs
    },
    "Baseline": {
        "parent": PROJ / "runs_nct9_baseline",
        "explicit_seeds": None,
    },
    # Post-audit additions (single seed each, started 2026-04-19)
    "LogitNorm+SN": {
        "parent": PROJ / "runs_nct9_logitnorm_sn",
        "explicit_seeds": {1: "20260419_214645"},
    },
    "JEM (SGLD-fixed)": {
        "parent": PROJ / "runs_nct9_jem_lambda001_sgldfixed",
        "explicit_seeds": {1: "20260419_214707"},
    },
    # UNI foundation-model fine-tunes (single seed each; FEVER-OOD penalty was
    # diagnosed as a no-op in these runs — sigma_min(W) stayed above 0.1 hinge
    # threshold throughout Stage 2). Output dirs are at jem_8class root, NOT
    # inside breast_jem_project, hence PROJ.parent.
    "UNI+JEM (lambda=1.0, FEVER-inactive)": {
        "parent": PROJ.parent / "runs_nct9_uni_lora_jem",
        "explicit_seeds": {1: "20260422_191352"},
    },
    "UNI+JEM (lambda=0.001, FEVER-inactive)": {
        "parent": PROJ.parent / "runs_nct9_uni_lora_jem_lam001",
        "explicit_seeds": {1: "20260426_141105"},
    },
    # FEVER-active re-runs (sigma_target=2.5; launched 2026-05-04). Uncomment
    # and add the Stage 2 timestamps once both runs complete.
    # "UNI+JEM (lambda=1.0, FEVER-active)": {
    #     "parent": PROJ.parent / "runs_nct9_uni_lora_jem_fever_t25",
    #     "explicit_seeds": {1: "<TIMESTAMP_TBD>"},
    # },
    # "UNI+JEM (lambda=0.001, FEVER-active)": {
    #     "parent": PROJ.parent / "runs_nct9_uni_lora_jem_lam001_fever_t25",
    #     "explicit_seeds": {1: "20260504_171145"},
    # },
}

CORRUPTIONS = ["blur", "brightness", "gaussian_noise", "stain_shift"]

# ---------------- Method extraction ----------------
# ood_eval.py builds keys via:
#   safe_name = method_name.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
#   results[f"auroc_{safe_name}"] = auroc
#
# Some method names embed an auto-tuned temperature, so we use prefix matching
# rather than exact keys for those cases.
METHOD_MATCHERS = [
    ("Energy",        lambda k: k == "auroc_Energy"),
    ("Softmax",       lambda k: k == "auroc_Softmax"),
    ("Temp Energy",   lambda k: k.startswith("auroc_Temp_Energy_T")),
    ("ReAct+E",       lambda k: k == "auroc_ReAct_+_Energy"),
    ("ReAct+T",       lambda k: k.startswith("auroc_ReAct_+_Temp_T")),
    ("KNN",           lambda k: k.startswith("auroc_KNN_k")),
    ("ViM",           lambda k: k.startswith("auroc_ViM_D_p")),
    ("Mahalanobis",   lambda k: k == "auroc_Mahalanobis"),
    ("Mahalanobis++", lambda k: k == "auroc_Mahalanobis++"),
    ("GEN",           lambda k: k.startswith("auroc_GEN_g")),
    ("NNGuide",       lambda k: k.startswith("auroc_NNGuide_k")),
]
METHOD_ORDER = [m for m, _ in METHOD_MATCHERS]

FPR_MATCHERS = [
    ("Energy",        lambda k: k == "fpr95_Energy"),
    ("Softmax",       lambda k: k == "fpr95_Softmax"),
    ("Temp Energy",   lambda k: k.startswith("fpr95_Temp_Energy_T")),
    ("ReAct+E",       lambda k: k == "fpr95_ReAct_+_Energy"),
    ("ReAct+T",       lambda k: k.startswith("fpr95_ReAct_+_Temp_T")),
    ("KNN",           lambda k: k.startswith("fpr95_KNN_k")),
    ("ViM",           lambda k: k.startswith("fpr95_ViM_D_p")),
    ("Mahalanobis",   lambda k: k == "fpr95_Mahalanobis"),
    ("Mahalanobis++", lambda k: k == "fpr95_Mahalanobis++"),
    ("GEN",           lambda k: k.startswith("fpr95_GEN_g")),
    ("NNGuide",       lambda k: k.startswith("fpr95_NNGuide_k")),
]


def extract_aurocs(metrics):
    out = {}
    for method, predicate in METHOD_MATCHERS:
        for key, val in metrics.items():
            if predicate(key):
                out[method] = float(val)
                break
    return out


def extract_fprs(metrics):
    out = {}
    for method, predicate in FPR_MATCHERS:
        for key, val in metrics.items():
            if predicate(key):
                out[method] = float(val)
                break
    return out


def get_seed(run_dir: Path):
    args_path = run_dir / "args.json"
    if not args_path.exists():
        return None
    try:
        with open(args_path) as f:
            return int(json.load(f).get("seed", -1))
    except Exception:
        return None


def collect_family(family_name, parent_dir: Path, explicit_seeds):
    """Return list of (seed, corruption, aurocs_dict, fprs_dict)."""
    results = []
    if explicit_seeds is not None:
        run_pairs = [(seed, parent_dir / ts) for seed, ts in explicit_seeds.items()]
    else:
        run_pairs = []
        for run_dir in sorted(parent_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            if not (run_dir / "best_model.pt").exists():
                continue
            seed = get_seed(run_dir)
            if seed is not None:
                run_pairs.append((seed, run_dir))

    for seed, run_dir in run_pairs:
        for corr in CORRUPTIONS:
            metrics_path = run_dir / f"ood_corrupted_{corr}" / "ood_metrics.json"
            if not metrics_path.exists():
                continue
            try:
                with open(metrics_path) as f:
                    metrics = json.load(f)
            except Exception as e:
                print(f"  WARN: cannot read {metrics_path}: {e}")
                continue
            # uni_ood_eval.py wraps metrics under a "metrics" sub-key while
            # ood_eval.py writes them at the top level. Handle both schemas.
            if isinstance(metrics, dict) and isinstance(metrics.get("metrics"), dict):
                metrics = metrics["metrics"]
            aurocs = extract_aurocs(metrics)
            fprs = extract_fprs(metrics)
            results.append((seed, corr, aurocs, fprs))
    return results


def fmt_mean_std(values):
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.3f}*"  # asterisk = single seed
    m = statistics.mean(values)
    s = statistics.stdev(values)
    return f"{m:.3f} ± {s:.3f}"


def print_family_summary(family_results):
    print("=" * 78)
    print("COLLECTION SUMMARY")
    print("=" * 78)
    for family_name, rows in family_results.items():
        seeds = sorted({s for s, _, _, _ in rows})
        seed_corr = defaultdict(set)
        for s, c, _, _ in rows:
            seed_corr[s].add(c)
        complete = sum(1 for cs in seed_corr.values() if len(cs) == len(CORRUPTIONS))
        print(f"  {family_name:22s}  seeds={seeds}  cells={len(rows):3d}  "
              f"complete={complete}/{len(seeds)}")
    print()


def print_method_tables(grouped):
    families = list(FAMILIES.keys())
    print("=" * 78)
    print("CORRUPTED-OOD MATRIX  (AUROC, mean ± std across seeds)")
    print("=" * 78)
    print("Asterisk (*) marks single-seed cells.\n")

    for method in METHOD_ORDER:
        print(f"### {method}\n")
        header = "| Corruption | " + " | ".join(families) + " |"
        sep    = "|---" + "|---" * len(families) + "|"
        print(header)
        print(sep)
        for corr in CORRUPTIONS:
            row = [f"`{corr}`"]
            for fam in families:
                values = [v for _, v in grouped["auroc"].get((fam, corr, method), [])]
                row.append(fmt_mean_std(values))
            print("| " + " | ".join(row) + " |")
        print()


def print_best_method_table(grouped):
    families = list(FAMILIES.keys())
    print("=" * 78)
    print("BEST METHOD PER (family, corruption) CELL")
    print("=" * 78)
    print("Format: method (mean AUROC)\n")
    print("| Corruption | " + " | ".join(families) + " |")
    print("|---" + "|---" * len(families) + "|")

    for corr in CORRUPTIONS:
        row = [f"`{corr}`"]
        for fam in families:
            best_method = None
            best_mean = -1.0
            for method in METHOD_ORDER:
                values = [v for _, v in grouped["auroc"].get((fam, corr, method), [])]
                if not values:
                    continue
                m = statistics.mean(values)
                if m > best_mean:
                    best_mean = m
                    best_method = method
            row.append(f"**{best_method}** ({best_mean:.3f})" if best_method else "—")
        print("| " + " | ".join(row) + " |")
    print()


def write_csv(grouped, outpath):
    """Dump every per-seed cell to a flat CSV."""
    rows = []
    for kind in ("auroc", "fpr95"):
        for (family, corr, method), entries in grouped[kind].items():
            for seed, val in entries:
                rows.append({
                    "metric": kind,
                    "family": family,
                    "corruption": corr,
                    "method": method,
                    "seed": seed,
                    "value": val,
                })
    rows.sort(key=lambda r: (r["metric"], r["family"], r["corruption"], r["method"], r["seed"]))
    with open(outpath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "family", "corruption", "method", "seed", "value"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {outpath}  ({len(rows)} rows)")


def main():
    # Collect
    family_results = {}
    for fam, cfg in FAMILIES.items():
        family_results[fam] = collect_family(fam, cfg["parent"], cfg["explicit_seeds"])

    print_family_summary(family_results)

    # Group: grouped[metric_kind][(family, corruption, method)] -> [(seed, value), ...]
    grouped = {"auroc": defaultdict(list), "fpr95": defaultdict(list)}
    for fam, rows in family_results.items():
        for seed, corr, aurocs, fprs in rows:
            for m, v in aurocs.items():
                grouped["auroc"][(fam, corr, m)].append((seed, v))
            for m, v in fprs.items():
                grouped["fpr95"][(fam, corr, m)].append((seed, v))

    print_method_tables(grouped)
    print_best_method_table(grouped)

    # FPR@95 best-method-per-cell (lower is better)
    families = list(FAMILIES.keys())
    print("=" * 78)
    print("BEST METHOD PER CELL (FPR@95, lower is better)")
    print("=" * 78)
    print()
    print("| Corruption | " + " | ".join(families) + " |")
    print("|---" + "|---" * len(families) + "|")
    for corr in CORRUPTIONS:
        row = [f"`{corr}`"]
        for fam in families:
            best_method = None
            best_mean = float("inf")
            for method in METHOD_ORDER:
                values = [v for _, v in grouped["fpr95"].get((fam, corr, method), [])]
                if not values:
                    continue
                m = statistics.mean(values)
                if m < best_mean:
                    best_mean = m
                    best_method = method
            row.append(f"**{best_method}** ({best_mean:.3f})" if best_method else "—")
        print("| " + " | ".join(row) + " |")
    print()

    # CSV dump
    csv_path = PROJ / "summary" / "corrupted_ood_matrix.csv"
    csv_path.parent.mkdir(exist_ok=True)
    write_csv(grouped, csv_path)


if __name__ == "__main__":
    main()

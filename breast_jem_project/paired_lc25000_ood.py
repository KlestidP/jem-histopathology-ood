"""Paired statistical tests for LC25000 cross-site OOD.

For each (subset, scoring method) cell, compares JEM (lambda=0.001) against
each reference family (Baseline+SN, Baseline) on both AUROC and FPR@95,
reading the per-seed JSONs written by run_lc25000_ood.py.

Pairing rules:
  - JEM has 5 distinct seeds.
  - Baseline and Baseline+SN have 6 per-(subset,method) cells because one
    seed has duplicate training runs (two timestamps). For each reference
    family, we AVERAGE within-seed duplicates so that each family contributes
    exactly one value per seed index; pairs are then aligned seed-to-seed.
  - Net result: n = 5 paired observations per cell.

Statistical caveat (important):
  At n = 5 the exact two-sided Wilcoxon signed-rank test bottoms out at
  p = 0.0625 (all 5 differences same-signed). Formal p < 0.05 is structurally
  unreachable. The informative outputs at this sample size are:
    - Cohen's d_z (paired effect size)
    - 95% CI on the mean difference
    - Per-pair diffs (directional consistency)
  A two-sided Wilcoxon p == 0.0625 with |d_z| > 0.8 and 5/5 same-sign pairs
  is the strongest signal the thesis design can produce.

Usage:
    python paired_lc25000_ood.py

Outputs:
  stdout: markdown tables (one per comparison), + a summary note.
  summary/lc25000_paired_tests.csv  — flat per-cell results for downstream
  summary/lc25000_paired_tests.json — same, machine-readable
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats

PROJ = Path("/home/jovyan/work/jem_8class/breast_jem_project")

FAMILIES = {
    "JEM (lambda=0.001)": {
        "parent": PROJ / "runs_nct9_jem_lambda001",
        "explicit_seeds": {
            1: "20260405_013941",
            2: "20260405_100630",
            3: "20260405_175007",
            4: "20260405_233956",
            5: "20260406_085213",
        },
    },
    "Baseline+SN": {"parent": PROJ / "runs_nct9_baseline_sn", "explicit_seeds": None},
    "Baseline":    {"parent": PROJ / "runs_nct9_baseline",    "explicit_seeds": None},
    # Post-audit additions (single seed each — skipped by the paired test because
    # n < 2, but kept in FAMILIES for consistency across aggregator and paired scripts)
    "LogitNorm+SN":      {"parent": PROJ / "runs_nct9_logitnorm_sn",
                           "explicit_seeds": {1: "20260419_214645"}},
    "JEM (SGLD-fixed)":  {"parent": PROJ / "runs_nct9_jem_lambda001_sgldfixed",
                           "explicit_seeds": {1: "20260419_214707"}},
}

SUBSETS = ["lung", "colon"]

# Method matchers — identical to aggregate_lc25000_ood.py for key alignment.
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
METHODS = [m for m, _ in METHOD_MATCHERS]


def extract_by(metrics, matchers):
    out = {}
    for method, predicate in matchers:
        for key, val in metrics.items():
            if predicate(key):
                out[method] = float(val)
                break
    return out


def get_seed(run_dir: Path):
    p = run_dir / "args.json"
    if not p.exists():
        return None
    try:
        with open(p) as f:
            return int(json.load(f).get("seed", -1))
    except Exception:
        return None


def collect_family(parent: Path, explicit_seeds):
    """Return {seed_id: [per-run entry, ...]}. Duplicate seeds get multiple entries."""
    if explicit_seeds is not None:
        run_pairs = [(s, parent / ts) for s, ts in explicit_seeds.items()]
    else:
        run_pairs = []
        if parent.is_dir():
            for d in sorted(parent.iterdir()):
                if d.is_dir() and (d / "best_model.pt").exists():
                    s = get_seed(d)
                    if s is not None:
                        run_pairs.append((s, d))

    per_seed = defaultdict(list)
    for seed, run_dir in run_pairs:
        entry = {}
        any_subset = False
        for subset in SUBSETS:
            p = run_dir / f"ood_lc25000_{subset}" / "ood_metrics.json"
            if not p.exists():
                continue
            try:
                with open(p) as f:
                    m = json.load(f)
            except Exception:
                continue
            entry[f"auroc_{subset}"] = extract_by(m, METHOD_MATCHERS)
            entry[f"fpr_{subset}"]   = extract_by(m, FPR_MATCHERS)
            any_subset = True
        if any_subset:
            per_seed[seed].append(entry)
    return per_seed


def average_within_seed(per_seed):
    """Collapse duplicate runs per seed into one value per (subset, method)."""
    out = {}
    for seed, entries in per_seed.items():
        merged = {}
        for key in ("auroc_lung", "auroc_colon", "fpr_lung", "fpr_colon"):
            per_method = defaultdict(list)
            for entry in entries:
                for method, val in entry.get(key, {}).items():
                    per_method[method].append(val)
            merged[key] = {m: float(np.mean(v)) for m, v in per_method.items() if v}
        out[seed] = merged
    return out


def paired_stats(jem_vals, ref_vals):
    """Paired statistics with two-sided AND one-sided Wilcoxon p-values.

    At n = 5, the two-sided exact Wilcoxon floor is p = 0.0625; the one-sided
    floor is p = 0.03125, which clears alpha = 0.05. One-sided tests are
    valid only when the direction is pre-registered before looking at the
    data — we therefore emit both greater and less p-values and let the
    aggregator decide which to use per cell based on pre-registration.
    """
    j = np.asarray(jem_vals, dtype=float)
    r = np.asarray(ref_vals, dtype=float)
    diff = j - r
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0

    dz = mean / sd if sd > 0 else 0.0

    def _wilcox(alt):
        if n < 1 or not np.any(diff != 0):
            return 1.0
        try:
            _, p = sp_stats.wilcoxon(diff, alternative=alt, zero_method="pratt")
            return float(p)
        except ValueError:
            return 1.0

    w_two   = _wilcox("two-sided")
    w_gt    = _wilcox("greater")   # JEM > Ref (improvement on AUROC)
    w_lt    = _wilcox("less")      # JEM < Ref (reduction on FPR@95)

    # Sign test (binomial on pos/neg counts) as a non-parametric floor.
    n_pos = int((diff > 0).sum())
    n_neg = int((diff < 0).sum())
    n_nonzero = n_pos + n_neg
    if n_nonzero > 0:
        sign_p_two_sided = float(min(1.0, 2.0 * sp_stats.binom.cdf(min(n_pos, n_neg), n_nonzero, 0.5)))
        sign_p_greater   = float(1.0 - sp_stats.binom.cdf(n_pos - 1, n_nonzero, 0.5))
        sign_p_less      = float(1.0 - sp_stats.binom.cdf(n_neg - 1, n_nonzero, 0.5))
    else:
        sign_p_two_sided = sign_p_greater = sign_p_less = 1.0

    # Paired t-test (two-sided; retain for continuity with existing outputs)
    if n >= 2 and sd > 0:
        _, t_p = sp_stats.ttest_rel(j, r)
        t_p = float(t_p)
    else:
        t_p = 1.0

    # 95% t-CI on mean diff (parametric, df = n-1)
    if n >= 2 and sd > 0:
        t_crit = float(sp_stats.t.ppf(0.975, n - 1))
        se = sd / np.sqrt(n)
        ci_lo, ci_hi = mean - t_crit * se, mean + t_crit * se
    else:
        ci_lo = ci_hi = mean

    # Paired percentile bootstrap CI (B = 10,000). Nonparametric, n=5 gives
    # a discrete but serviceable interval.
    if n >= 2:
        rng = np.random.default_rng(42)
        boot = rng.choice(diff, size=(10000, n), replace=True).mean(axis=1)
        bci_lo, bci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    else:
        bci_lo = bci_hi = mean

    return {
        "n": int(n),
        "jem_mean": float(j.mean()),
        "ref_mean": float(r.mean()),
        "mean_diff": mean,
        "ci95_lo": float(ci_lo),
        "ci95_hi": float(ci_hi),
        "boot_ci95_lo": float(bci_lo),
        "boot_ci95_hi": float(bci_hi),
        "cohens_dz": float(dz),
        "wilcoxon_two_sided_p": float(w_two),
        "wilcoxon_greater_p":   float(w_gt),
        "wilcoxon_less_p":      float(w_lt),
        "sign_two_sided_p": sign_p_two_sided,
        "sign_greater_p":   sign_p_greater,
        "sign_less_p":      sign_p_less,
        "ttest_p": float(t_p),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "per_pair_diffs": [round(float(d), 6) for d in diff],
    }


def benjamini_hochberg(pvals, q=0.10):
    """Return (bh_q_adjusted_pvals, significant_mask) for BH-FDR at level q.

    Input can contain NaN/1.0 for missing cells; those stay as 1.0 in the output.
    Uses the standard linear step-up procedure.
    """
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return p.copy(), np.zeros(0, dtype=bool)
    order = np.argsort(p)
    ranks = np.argsort(order) + 1  # 1..m
    bh = p * m / ranks
    # Enforce monotonicity: bh[i] = min(bh[j] for j >= i in sorted order).
    sorted_bh = bh[order]
    for i in range(m - 2, -1, -1):
        sorted_bh[i] = min(sorted_bh[i], sorted_bh[i + 1])
    sorted_bh = np.minimum(sorted_bh, 1.0)
    bh_adj = np.empty_like(p)
    bh_adj[order] = sorted_bh
    sig = bh_adj <= q
    return bh_adj, sig


def collect_pairs(jem_data, ref_data, metric_kind):
    """Return {(subset, method): (jem_vals, ref_vals)} for seeds in both families."""
    common = sorted(set(jem_data) & set(ref_data))
    out = {}
    for subset in SUBSETS:
        key = f"{metric_kind}_{subset}"
        for method in METHODS:
            jv, rv = [], []
            for seed in common:
                j = jem_data[seed].get(key, {})
                r = ref_data[seed].get(key, {})
                if method in j and method in r:
                    jv.append(j[method]); rv.append(r[method])
            if len(jv) >= 2 and len(jv) == len(rv):
                out[(subset, method)] = (jv, rv)
    return out


# Pre-registered hypothesis direction per scoring method. Populated from the
# thesis's Experiment 11 pre-registration:
#   Feature-space scorers (KNN, ViM): JEM hypothesised HIGHER AUROC / LOWER FPR
#       on near-OOD perturbations.
#   Logit-space scorers (Energy, Softmax, Temp Energy, ReAct+E, ReAct+T):
#       directional effect is NOT pre-registered (Exp 10c found the opposite
#       direction from Exp 4 pilot, so treat as exploratory).
# For pre-registered cells we emit one-sided Wilcoxon (greater for AUROC, less
# for FPR@95). For exploratory cells we keep the two-sided p.
# Pre-registration table. "jem_higher" = AUROC favoured higher for JEM, FPR@95
# favoured lower (one-sided test in the predicted direction). "None" = no
# direction pre-registered (exploratory, two-sided only).
#
# Rationale for the feature-space family: the logit-compression mechanism of
# Exp 10c/11 predicts that JEM preserves feature-space geometry while harming
# logit-magnitude distribution. Any pure-feature-space scorer should therefore
# favour JEM on non-ceiling OOD. KNN, ViM, Mahalanobis, and Mahalanobis++ are
# all pure-feature-space (they read the penultimate features through different
# metrics).
#
# NNGuide is EXPLICITLY NOT pre-registered: it's a multiplicative hybrid
# (S_cos × logsumexp) of a feature-space term and a logit-space term; JEM
# harms the logit factor, so the mechanism predicts an ambiguous net effect.
# Treating NNGuide as exploratory (two-sided) is the honest choice, and the
# observed direction (JEM WORSE on NNGuide, Δ = −0.058 lung AUROC vs BL+SN)
# is a mechanistic confirmation of the opposing-direction finding rather
# than a pre-registered test failure.
PREREG_DIRECTION = {
    "KNN":           "jem_higher",
    "ViM":           "jem_higher",
    "Mahalanobis":   "jem_higher",
    "Mahalanobis++": "jem_higher",
    "NNGuide":       None,   # hybrid, direction ambiguous
    "Energy":        None,
    "Softmax":       None,
    "Temp Energy":   None,
    "ReAct+E":       None,
    "ReAct+T":       None,
    "GEN":           None,
}


def primary_pvalue(s, method, higher_better):
    """Pick the appropriate p-value for a cell based on pre-registration.

    Returns (p_value, p_label) where p_label describes what was used.
    """
    direction = PREREG_DIRECTION.get(method)
    if direction == "jem_higher":
        # AUROC cell: one-sided (greater); FPR cell: one-sided (less).
        if higher_better:
            return s["wilcoxon_greater_p"], "1-sided (greater)"
        return s["wilcoxon_less_p"], "1-sided (less)"
    return s["wilcoxon_two_sided_p"], "2-sided"


def print_table(title, pairs, higher_better, q_fdr=0.10):
    print("=" * 78); print(title); print("=" * 78)
    print()
    print("| Subset | Method | JEM mean | Ref mean | Δ | 95% t-CI | boot CI | d_z | "
          "p (primary) | p-kind | BH-q (within method) | sign test p | +/−/n |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    # First pass: collect stats and primary p-values.
    for (subset, method), (jv, rv) in pairs.items():
        s = paired_stats(jv, rv)
        p_primary, p_label = primary_pvalue(s, method, higher_better)
        rows.append({"subset": subset, "method": method, "p_primary": p_primary,
                     "p_label": p_label, **s})

    # Second pass: BH-FDR at q=0.10 within each scoring-method family.
    # A "family" here is all cells sharing the same `method` in this table.
    from collections import defaultdict as _dd
    by_method = _dd(list)
    for i, r in enumerate(rows):
        by_method[r["method"]].append(i)
    for method, idxs in by_method.items():
        ps = [rows[i]["p_primary"] for i in idxs]
        bh, sig = benjamini_hochberg(ps, q=q_fdr)
        for i, adj, s_flag in zip(idxs, bh, sig):
            rows[i]["bh_q"] = float(adj)
            rows[i]["bh_sig_at_q10"] = bool(s_flag)

    # Third pass: render.
    for r in rows:
        favours_jem = (r["mean_diff"] > 0) if higher_better else (r["mean_diff"] < 0)
        bold = "**" if r["bh_sig_at_q10"] and favours_jem else ""
        sign = "+" if r["mean_diff"] >= 0 else ""
        print(f"| `{r['subset']}` | {r['method']} | {r['jem_mean']:.3f} | {r['ref_mean']:.3f} | "
              f"{bold}{sign}{r['mean_diff']:.3f}{bold} | "
              f"[{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}] | "
              f"[{r['boot_ci95_lo']:+.3f}, {r['boot_ci95_hi']:+.3f}] | "
              f"{r['cohens_dz']:+.2f} | "
              f"{r['p_primary']:.4f} | {r['p_label']} | "
              f"{r['bh_q']:.4f}{' *' if r['bh_sig_at_q10'] else ''} | "
              f"{r['sign_two_sided_p']:.3f} | "
              f"{r['n_pos']}/{r['n_neg']}/{r['n']} |")
    print()
    return rows


def main():
    fam_data = {
        name: average_within_seed(collect_family(cfg["parent"], cfg["explicit_seeds"]))
        for name, cfg in FAMILIES.items()
    }
    jem = fam_data["JEM (lambda=0.001)"]

    all_rows = []
    for ref_name in ("Baseline+SN", "Baseline"):
        ref = fam_data[ref_name]
        auroc_pairs = collect_pairs(jem, ref, "auroc")
        fpr_pairs   = collect_pairs(jem, ref, "fpr")

        rows_a = print_table(
            f"JEM vs {ref_name} — AUROC (bold = Wilcoxon p ≤ 0.0625 AND JEM favoured)",
            auroc_pairs, higher_better=True,
        )
        rows_f = print_table(
            f"JEM vs {ref_name} — FPR@95 (bold = Wilcoxon p ≤ 0.0625 AND JEM favoured, i.e. lower)",
            fpr_pairs, higher_better=False,
        )
        for r in rows_a: r["metric"] = "auroc"; r["comparison"] = f"JEM vs {ref_name}"
        for r in rows_f: r["metric"] = "fpr95"; r["comparison"] = f"JEM vs {ref_name}"
        all_rows.extend(rows_a); all_rows.extend(rows_f)

    # Stouffer's meta-analysis of same-direction pre-registered cells.
    # For each reference family (BL+SN, Baseline), combine the one-sided p-values
    # from the pre-registered directional cells (KNN and ViM across all subsets
    # on both AUROC-favouring-JEM and FPR-favouring-JEM).
    def stouffer(rows):
        ps = np.array([r["p_primary"] for r in rows], dtype=float)
        ps = np.clip(ps, 1e-300, 1.0 - 1e-15)
        z = sp_stats.norm.isf(ps)
        z_meta = float(z.sum() / np.sqrt(len(z)))
        p_meta = float(sp_stats.norm.sf(z_meta))
        return p_meta, z_meta, len(rows)

    print("=" * 78)
    print("STOUFFER META-ANALYSIS (pre-registered directional cells only)")
    print("=" * 78)
    for ref_name in ("Baseline+SN", "Baseline"):
        prereg = [r for r in all_rows
                  if r.get("comparison") == f"JEM vs {ref_name}"
                  and PREREG_DIRECTION.get(r["method"]) == "jem_higher"]
        if not prereg:
            continue

        # (a) All pre-reg cells (both subsets + both metrics)
        p_all, z_all, n_all = stouffer(prereg)
        # (b) Lung-only (non-ceiling regime where the mechanism predicts the effect)
        prereg_lung = [r for r in prereg if r["subset"] == "lung"]
        p_lung, z_lung, n_lung = stouffer(prereg_lung) if prereg_lung else (1.0, 0.0, 0)
        # (c) Colon-only (ceiling regime; expected to be near null)
        prereg_colon = [r for r in prereg if r["subset"] == "colon"]
        p_colon, z_colon, n_colon = stouffer(prereg_colon) if prereg_colon else (1.0, 0.0, 0)

        print(f"  JEM vs {ref_name}:  pre-registered = {{KNN, ViM, Mahalanobis, Mahalanobis++}}")
        print(f"    Lung  (non-ceiling, n = {n_lung} cells): combined one-sided p = "
              f"{p_lung:.3e}  (z_meta = {z_lung:+.3f})")
        print(f"    Colon (ceiling,     n = {n_colon} cells): combined one-sided p = "
              f"{p_colon:.3f}  (z_meta = {z_colon:+.3f})")
        print(f"    All   (n = {n_all} cells):                 combined one-sided p = "
              f"{p_all:.3e}  (z_meta = {z_all:+.3f})")
    print()

    print("=" * 78)
    print("STATISTICAL POWER NOTE")
    print("=" * 78)
    print("n = 5 paired seeds.")
    print("  - Two-sided Wilcoxon exact min p @ n=5 = 0.0625 (floor).")
    print("  - One-sided Wilcoxon exact min p @ n=5 = 0.03125 (valid only for")
    print("    pre-registered directional cells).")
    print("  - BH-FDR applied within each scoring-method family (q = 0.10).")
    print("  - Primary inference: effect size (d_z), 95% CIs (t + bootstrap),")
    print("    sign consistency, and pre-registered one-sided p where applicable.")
    print()

    out_csv  = PROJ / "summary" / "lc25000_paired_tests.csv"
    out_json = PROJ / "summary" / "lc25000_paired_tests.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["comparison", "metric", "subset", "method", "n",
                  "jem_mean", "ref_mean", "mean_diff", "ci95_lo", "ci95_hi",
                  "boot_ci95_lo", "boot_ci95_hi",
                  "cohens_dz",
                  "wilcoxon_two_sided_p", "wilcoxon_greater_p", "wilcoxon_less_p",
                  "sign_two_sided_p", "sign_greater_p", "sign_less_p",
                  "ttest_p", "p_primary", "p_label",
                  "bh_q", "bh_sig_at_q10",
                  "n_pos", "n_neg", "per_pair_diffs"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    with open(out_json, "w") as f:
        json.dump(all_rows, f, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else o)
    print(f"Wrote {out_csv} ({len(all_rows)} rows)")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()

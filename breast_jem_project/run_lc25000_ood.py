"""
Sweep ood_eval.py over (3 model families × 5-6 seeds × 2 LC25000 subsets).

This mirrors the corrupted-OOD sweep that produced the Experiment 11 matrix,
but the OOD source here is a different-lab H&E dataset (LC25000, lung + colon)
rather than synthetic corruptions. Results land in each run directory under
`ood_lc25000_lung/` and `ood_lc25000_colon/` so that `aggregate_lc25000_ood.py`
can walk them the same way `aggregate_corrupted_ood.py` walks the corruption
cells.

Prerequisite: run `prepare_lc25000.py` first to materialize the two OOD trees.

----------------------------------------------------------------------------
Usage
----------------------------------------------------------------------------
    # Full sweep (all families × all their seeds × both subsets):
    python run_lc25000_ood.py --lc25000-root /path/to/lc25000_ood

    # Just one family, one subset (handy for smoke-tests):
    python run_lc25000_ood.py --lc25000-root /path/to/lc25000_ood \\
        --families "JEM (lambda=0.001)" --subsets colon

    # Re-run even if ood_metrics.json exists (default skips finished cells):
    python run_lc25000_ood.py --lc25000-root /path/to/lc25000_ood --force

All cells are skipped by default if the destination already contains
`ood_metrics.json`, so the script is safe to resume.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Default paths — match aggregate_corrupted_ood.py so the sweep and the
# aggregator agree on where runs live. Overridable via CLI.
# ---------------------------------------------------------------------------
DEFAULT_PROJ = Path("/home/jovyan/work/jem_8class/breast_jem_project")
DEFAULT_ID_DATA_ROOT = Path("/home/jovyan/work/datasets/nct_crc_9class")

# Same family structure as aggregate_corrupted_ood.py.
FAMILIES = {
    "JEM (lambda=0.001)": {
        "parent_rel": "runs_nct9_jem_lambda001",
        "explicit_seeds": {
            1: "20260405_013941",
            2: "20260405_100630",
            3: "20260405_175007",
            4: "20260405_233956",
            5: "20260406_085213",
        },
    },
    "Baseline+SN": {
        "parent_rel": "runs_nct9_baseline_sn",
        "explicit_seeds": None,  # walk all subdirs with best_model.pt
    },
    "Baseline": {
        "parent_rel": "runs_nct9_baseline",
        "explicit_seeds": None,
    },
    # Post-audit additions (single seed each, started 2026-04-19)
    "LogitNorm+SN": {
        "parent_rel": "runs_nct9_logitnorm_sn",
        "explicit_seeds": {1: "20260419_214645"},
    },
    "JEM (SGLD-fixed)": {
        "parent_rel": "runs_nct9_jem_lambda001_sgldfixed",
        "explicit_seeds": {1: "20260419_214707"},
    },
}

SUBSETS = ["lung", "colon"]


def get_seed(run_dir: Path) -> int | None:
    args_path = run_dir / "args.json"
    if not args_path.exists():
        return None
    try:
        with open(args_path) as f:
            return int(json.load(f).get("seed", -1))
    except Exception:
        return None


def enumerate_runs(proj: Path, family: str) -> list[tuple[int, Path]]:
    cfg = FAMILIES[family]
    parent = proj / cfg["parent_rel"]
    if not parent.is_dir():
        print(f"  [warn] family parent missing: {parent}", file=sys.stderr)
        return []
    if cfg["explicit_seeds"] is not None:
        out = []
        for seed, ts in cfg["explicit_seeds"].items():
            run = parent / ts
            if (run / "best_model.pt").exists():
                out.append((seed, run))
            else:
                print(f"  [warn] missing checkpoint: {run}/best_model.pt", file=sys.stderr)
        return out
    # Walk subdirs that have a best_model.pt and a seed in args.json.
    out = []
    for run in sorted(parent.iterdir()):
        if not run.is_dir() or not (run / "best_model.pt").exists():
            continue
        seed = get_seed(run)
        if seed is not None:
            out.append((seed, run))
    return out


def run_one(checkpoint: Path, id_data_root: Path, ood_root: Path,
            output_dir: Path, extra_args: list[str],
            proj: Path) -> tuple[bool, str]:
    """Invoke ood_eval.py for a single (checkpoint, OOD subset) cell.

    Returns (success, last_lines_of_stdout_if_failed).
    """
    cmd = [
        sys.executable, "ood_eval.py",
        "--checkpoint", str(checkpoint),
        "--id-root",    str(id_data_root / "val"),
        "--train-root", str(id_data_root / "train"),
        "--ood-root",   str(ood_root),
        "--output",     str(output_dir),
        *extra_args,
    ]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True,
                              cwd=str(proj))
    except Exception as e:
        return False, f"failed to launch: {e}"
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-15:])
        err = "\n".join((proc.stderr or "").splitlines()[-15:])
        return False, f"[stdout tail]\n{tail}\n[stderr tail]\n{err}"
    return True, ""


def main():
    parser = argparse.ArgumentParser(description="Sweep ood_eval.py over LC25000 lung + colon.")
    parser.add_argument("--proj", type=str, default=str(DEFAULT_PROJ),
                        help="Project root containing runs_nct9_*.")
    parser.add_argument("--id-data-root", type=str, default=str(DEFAULT_ID_DATA_ROOT),
                        help="Path with {train,val}/ for NCT-CRC 9-class (ID).")
    parser.add_argument("--lc25000-root", type=str, required=True,
                        help="Output root of prepare_lc25000.py (contains lung/ and colon/).")
    parser.add_argument("--families", nargs="+", default=list(FAMILIES.keys()),
                        choices=list(FAMILIES.keys()),
                        help="Which families to sweep (default: all).")
    parser.add_argument("--subsets", nargs="+", choices=SUBSETS, default=SUBSETS,
                        help="Which LC25000 subsets to evaluate (default: both).")
    parser.add_argument("--force", action="store_true",
                        help="Re-run even if ood_metrics.json already exists.")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="Pass everything after -- to ood_eval.py verbatim.")
    args = parser.parse_args()

    # argparse.REMAINDER puts the separator `--` into the list; drop it.
    extra_args = [a for a in args.extra if a != "--"]

    proj = Path(args.proj).resolve()
    id_data_root = Path(args.id_data_root).resolve()
    lc25000_root = Path(args.lc25000_root).resolve()

    # Sanity-check prerequisites up front so we don't fail 30 minutes in.
    if not (id_data_root / "val").is_dir() or not (id_data_root / "train").is_dir():
        raise SystemExit(f"ERROR: --id-data-root must contain train/ and val/. Got: {id_data_root}")

    subset_ood_roots = {}
    for subset in args.subsets:
        path = lc25000_root / subset / "val"
        if not path.is_dir():
            raise SystemExit(
                f"ERROR: {path} not found — did you run prepare_lc25000.py first?"
            )
        subset_ood_roots[subset] = path

    # Build the full plan.
    plan = []
    for family in args.families:
        for seed, run in enumerate_runs(proj, family):
            for subset in args.subsets:
                out_dir = run / f"ood_lc25000_{subset}"
                plan.append((family, seed, run, subset, out_dir))

    print(f"Project     : {proj}")
    print(f"ID data     : {id_data_root}")
    print(f"LC25000 root: {lc25000_root}")
    print(f"Families    : {args.families}")
    print(f"Subsets     : {args.subsets}")
    print(f"Total cells : {len(plan)}")
    if extra_args:
        print(f"Extra args  : {extra_args}")
    print()

    done, skipped, failed = 0, 0, 0
    t_start = time.time()

    for i, (family, seed, run, subset, out_dir) in enumerate(plan, 1):
        metrics_path = out_dir / "ood_metrics.json"
        prefix = f"[{i}/{len(plan)}]"
        label  = f"{family} seed={seed} subset={subset}"

        if metrics_path.exists() and not args.force:
            print(f"{prefix} SKIP  {label}  (exists: {metrics_path})")
            skipped += 1
            continue

        print(f"{prefix} RUN   {label}")
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        ok, err = run_one(
            checkpoint=run / "best_model.pt",
            id_data_root=id_data_root,
            ood_root=subset_ood_roots[subset],
            output_dir=out_dir,
            extra_args=extra_args,
            proj=proj,
        )
        dt = time.time() - t0
        if ok:
            print(f"{prefix} OK    {label}  ({dt:.1f}s)  -> {metrics_path}")
            done += 1
        else:
            print(f"{prefix} FAIL  {label}  ({dt:.1f}s)\n{err}\n")
            failed += 1

    total_dt = time.time() - t_start
    print()
    print(f"Sweep finished in {total_dt/60:.1f} min.  "
          f"done={done}  skipped={skipped}  failed={failed}  total={len(plan)}")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()

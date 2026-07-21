"""Sweep ood_eval.py over the 4-corruption matrix for Experiment 11.

Sibling of run_lc25000_ood.py with one axis swapped: subsets -> corruptions.
Writes each (family, seed, corruption) cell's metrics to
<run_dir>/ood_corrupted_<corruption>/ood_metrics.json.

Prerequisite: the four corruption trees already exist (from
create_corrupted_ood.py at `<corrupted_ood_root>/<corruption>/<class>/*.png`).

----------------------------------------------------------------------------
Usage
----------------------------------------------------------------------------
    # Full sweep across every family × seed × 4 corruptions:
    python run_corruptions_ood.py \\
        --corrupted-root /path/to/nct_crc_9class_corrupted

    # Force re-run (default skips cells with existing ood_metrics.json):
    python run_corruptions_ood.py --corrupted-root ... --force

    # Pass extra args through to ood_eval.py (e.g. num-workers for shm-limited
    # environments):
    python run_corruptions_ood.py --corrupted-root ... --extra --num-workers 0

All cells are skipped by default if ood_metrics.json already exists -- safe to
resume after interruption.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_PROJ = Path("/home/jovyan/work/jem_8class/breast_jem_project")
DEFAULT_ID_DATA_ROOT = Path("/home/jovyan/work/datasets/nct_crc_9class")

# Same family structure as aggregate_corrupted_ood.py / run_lc25000_ood.py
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
        "explicit_seeds": None,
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

CORRUPTIONS = ["blur", "brightness", "gaussian_noise", "stain_shift"]


def get_seed(run_dir: Path):
    args_path = run_dir / "args.json"
    if not args_path.exists():
        return None
    try:
        with open(args_path) as f:
            return int(json.load(f).get("seed", -1))
    except Exception:
        return None


def enumerate_runs(proj: Path, family: str):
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
    out = []
    for run in sorted(parent.iterdir()):
        if not run.is_dir() or not (run / "best_model.pt").exists():
            continue
        seed = get_seed(run)
        if seed is not None:
            out.append((seed, run))
    return out


def run_one(checkpoint: Path, id_data_root: Path, ood_root: Path,
            output_dir: Path, extra_args, proj: Path):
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
    parser = argparse.ArgumentParser(description="Sweep ood_eval.py over 4 corruption types.")
    parser.add_argument("--proj", type=str, default=str(DEFAULT_PROJ))
    parser.add_argument("--id-data-root", type=str, default=str(DEFAULT_ID_DATA_ROOT),
                        help="Path with {train,val}/ for NCT-CRC-9class (ID).")
    parser.add_argument("--corrupted-root", type=str, required=True,
                        help="Output root of create_corrupted_ood.py (contains "
                             "blur/, brightness/, gaussian_noise/, stain_shift/).")
    parser.add_argument("--families", nargs="+", default=list(FAMILIES.keys()),
                        choices=list(FAMILIES.keys()))
    parser.add_argument("--corruptions", nargs="+", choices=CORRUPTIONS, default=CORRUPTIONS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                        help="Pass everything after -- to ood_eval.py verbatim.")
    args = parser.parse_args()

    extra_args = [a for a in args.extra if a != "--"]

    proj = Path(args.proj).resolve()
    id_data_root = Path(args.id_data_root).resolve()
    corrupted_root = Path(args.corrupted_root).resolve()

    if not (id_data_root / "val").is_dir() or not (id_data_root / "train").is_dir():
        raise SystemExit(f"ERROR: --id-data-root must contain train/ and val/. Got: {id_data_root}")

    corr_roots = {}
    for c in args.corruptions:
        p = corrupted_root / c
        if not p.is_dir():
            raise SystemExit(f"ERROR: {p} not found -- did you run create_corrupted_ood.py?")
        corr_roots[c] = p

    plan = []
    for family in args.families:
        for seed, run in enumerate_runs(proj, family):
            for c in args.corruptions:
                out_dir = run / f"ood_corrupted_{c}"
                plan.append((family, seed, run, c, out_dir))

    print(f"Project       : {proj}")
    print(f"ID data       : {id_data_root}")
    print(f"Corrupted root: {corrupted_root}")
    print(f"Families      : {args.families}")
    print(f"Corruptions   : {args.corruptions}")
    print(f"Total cells   : {len(plan)}")
    if extra_args:
        print(f"Extra args    : {extra_args}")
    print()

    done = skipped = failed = 0
    t_start = time.time()

    for i, (family, seed, run, corr, out_dir) in enumerate(plan, 1):
        metrics_path = out_dir / "ood_metrics.json"
        prefix = f"[{i}/{len(plan)}]"
        label = f"{family} seed={seed} corr={corr}"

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
            ood_root=corr_roots[corr],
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

"""
Prepare the LC25000 dataset (Borkowski et al., 2019) for use as a cross-site
OOD source. Creates two independent ImageFolder-compatible trees — one for the
lung subset, one for the colon subset — each a drop-in `--ood-root` for
`ood_eval.py`.

LC25000 is a histopathology dataset of 25,000 HE-stained images (768x768 JPEG,
augmented from 1,250 originals) covering five tissue subtypes:

    colon_aca  — colon adenocarcinoma          (5,000 imgs)
    colon_n    — benign colonic tissue         (5,000 imgs)
    lung_aca   — lung adenocarcinoma           (5,000 imgs)
    lung_n     — benign lung tissue            (5,000 imgs)
    lung_scc   — lung squamous cell carcinoma  (5,000 imgs)

Why two subsets? The colon subset is the clinically interesting "same organ,
different lab" near-OOD scenario for a model trained on NCT-CRC (colon).
The lung subset is the far-OOD "different organ, same modality" scenario.
Treating them separately lets the thesis matrix report both without mixing.

----------------------------------------------------------------------------
How to obtain LC25000
----------------------------------------------------------------------------
Kaggle (preferred — has the 1.8 GB zip pre-packaged):

    pip install kaggle  # configure ~/.kaggle/kaggle.json first
    kaggle datasets download -d andrewmvd/lung-and-colon-cancer-histopathological-images
    unzip lung-and-colon-cancer-histopathological-images.zip -d lc25000_raw

Alternative: GitHub mirror (tampapath/lung_colon_image_set) or the original
release linked from the paper (Borkowski et al., arXiv:1912.12142).

The script autodetects the standard Kaggle layout:

    <src>/lung_colon_image_set/colon_image_sets/{colon_aca, colon_n}/
    <src>/lung_colon_image_set/lung_image_sets/{lung_aca, lung_n, lung_scc}/

and also accepts flatter layouts (classes directly under <src>).

----------------------------------------------------------------------------
Usage
----------------------------------------------------------------------------
    python prepare_lc25000.py \\
        --src /path/to/lc25000_raw \\
        --out-root /path/to/lc25000_ood

    # Optional: subsample to match NCT-CRC val scale (~630/class, 9 classes).
    # The default is ALL images per class (5,000), which gives tighter OOD CIs.
    python prepare_lc25000.py --src SRC --out-root OUT --per-class-limit 500

Produces:

    <out-root>/lung/val/{lung_aca, lung_n, lung_scc}/*.jpeg   (symlinks)
    <out-root>/colon/val/{colon_aca, colon_n}/*.jpeg          (symlinks)

Then, for each model checkpoint, run:

    python ood_eval.py --checkpoint <run>/best_model.pt \\
        --id-root  <nct_crc_9class>/val \\
        --train-root <nct_crc_9class>/train \\
        --ood-root <out-root>/lung/val \\
        --output   <run>/ood_lc25000_lung

(and analogously for colon). See `run_lc25000_ood.py` for the full sweep.
"""

import argparse
import os
import random
from pathlib import Path

# Subset definitions — class folder names are verbatim from the LC25000 release.
SUBSETS = {
    "lung":  ["lung_aca", "lung_n", "lung_scc"],
    "colon": ["colon_aca", "colon_n"],
}

# Candidate parent directories for each subset, in the order we probe them.
# Kaggle packaging nests under `lung_colon_image_set/{lung,colon}_image_sets/`;
# direct extracts sometimes drop one level; paranoid users sometimes flatten.
SUBSET_CANDIDATE_PARENTS = {
    "lung": [
        "lung_colon_image_set/lung_image_sets",
        "lung_image_sets",
        ".",  # classes sit directly under <src>
    ],
    "colon": [
        "lung_colon_image_set/colon_image_sets",
        "colon_image_sets",
        ".",
    ],
}

IMAGE_EXTS = (".jpeg", ".jpg", ".png", ".tif", ".tiff")


def find_subset_root(src: Path, subset: str) -> Path:
    """Locate the parent directory that contains the subset's class folders.

    We consider a candidate valid if *every* class folder for the subset
    exists under it — partial matches would silently drop classes.
    """
    classes = SUBSETS[subset]
    for rel in SUBSET_CANDIDATE_PARENTS[subset]:
        parent = (src / rel).resolve()
        if all((parent / c).is_dir() for c in classes):
            return parent
    tried = "\n  ".join(str((src / r).resolve()) for r in SUBSET_CANDIDATE_PARENTS[subset])
    raise RuntimeError(
        f"Could not locate the '{subset}' subset under {src}.\n"
        f"Expected to find all of {classes} under one of:\n  {tried}"
    )


def link_subset(subset: str, src_parent: Path, out_subset_root: Path,
                per_class_limit: int | None, seed: int) -> int:
    """Symlink one subset (lung or colon) into ImageFolder layout.

    Output shape:
        <out_subset_root>/val/<class>/<image>.jpeg

    Returns the total number of symlinks created.
    """
    val_dir = out_subset_root / "val"
    rng = random.Random(seed)
    total = 0

    for cls in SUBSETS[subset]:
        cls_src = src_parent / cls
        cls_out = val_dir / cls
        cls_out.mkdir(parents=True, exist_ok=True)

        images = sorted(p for p in cls_src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if per_class_limit is not None and len(images) > per_class_limit:
            rng.shuffle(images)
            images = images[:per_class_limit]
            images.sort()  # deterministic names for downstream tooling

        n_linked = 0
        for img in images:
            link = cls_out / img.name
            if link.exists() or link.is_symlink():
                continue
            os.symlink(img.resolve(), link)
            n_linked += 1

        print(f"  [{subset}]  {cls:10s} -> {n_linked:5d} images ({cls_out})")
        total += n_linked

    return total


def main():
    parser = argparse.ArgumentParser(description="Prepare LC25000 as OOD source (lung + colon).")
    parser.add_argument("--src", type=str, required=True,
                        help="Path to extracted LC25000 (any common layout).")
    parser.add_argument("--out-root", type=str, required=True,
                        help="Output directory. Will contain lung/ and colon/ subdirs.")
    parser.add_argument("--per-class-limit", type=int, default=None,
                        help="Optional cap on images per class (default: all 5,000). "
                             "Use e.g. 500 to match NCT-CRC val scale.")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed for subsampling (only used with --per-class-limit).")
    parser.add_argument("--subsets", nargs="+", choices=["lung", "colon"],
                        default=["lung", "colon"],
                        help="Which subsets to prepare (default: both).")
    args = parser.parse_args()

    src = Path(args.src).resolve()
    out_root = Path(args.out_root).resolve()

    if not src.is_dir():
        raise SystemExit(f"ERROR: source directory not found: {src}")

    print(f"LC25000 source : {src}")
    print(f"Output root    : {out_root}")
    if args.per_class_limit is not None:
        print(f"Per-class limit: {args.per_class_limit} (seed={args.seed})")
    else:
        print("Per-class limit: none (linking ALL images)")
    print()

    grand_total = 0
    for subset in args.subsets:
        src_parent = find_subset_root(src, subset)
        print(f"Detected {subset} subset at: {src_parent}")
        out_subset_root = out_root / subset
        n = link_subset(subset, src_parent, out_subset_root, args.per_class_limit, args.seed)
        grand_total += n
        print(f"  -> {n} symlinks created for '{subset}' subset\n")

    print(f"Done. Total symlinks: {grand_total}")
    print("\nNext step: run OOD eval. For a single checkpoint:")
    print(f"  python ood_eval.py \\")
    print(f"      --checkpoint <run>/best_model.pt \\")
    print(f"      --id-root    <nct_crc_9class>/val \\")
    print(f"      --train-root <nct_crc_9class>/train \\")
    print(f"      --ood-root   {out_root}/colon/val \\")
    print(f"      --output     <run>/ood_lc25000_colon")
    print("\nOr use run_lc25000_ood.py to sweep all checkpoints.")


if __name__ == "__main__":
    main()

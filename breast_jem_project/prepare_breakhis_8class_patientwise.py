import argparse
import random
import shutil
from pathlib import Path


def extract_subtype_from_path(path: Path) -> str | None:
    """
    Expected class names (folder tokens):
      adenosis, fibroadenoma, phyllodes_tumor, tubular_adenoma,
      ductal_carcinoma, lobular_carcinoma, mucinous_carcinoma, papillary_carcinoma
    """
    parts = [p.lower() for p in path.parts]
    candidates = [
        "adenosis",
        "fibroadenoma",
        "phyllodes_tumor",
        "tubular_adenoma",
        "ductal_carcinoma",
        "lobular_carcinoma",
        "mucinous_carcinoma",
        "papillary_carcinoma",
    ]
    for c in candidates:
        if c in parts:
            return c
    return None


def extract_patient_id(path: Path) -> str:
    """
    BreaKHis filenames like:
      SOB_B_A-14-22549AB-400-001.png
    patient_id = everything before the last two '-' parts:
      -> SOB_B_A-14-22549AB
    """
    stem = path.stem
    parts = stem.split("-")
    if len(parts) > 2:
        return "-".join(parts[:-2])
    return stem


def collect_images(src_root: Path):
    histo_root = src_root / "histology_slides" / "breast"
    if not histo_root.is_dir():
        raise RuntimeError(f"Could not find histology_slides/breast inside {src_root}")

    samples = []
    for img_path in histo_root.rglob("*.png"):
        label = extract_subtype_from_path(img_path)
        if label is None:
            continue
        pid = extract_patient_id(img_path)
        samples.append((img_path, label, pid))

    if not samples:
        raise RuntimeError(f"No PNG images found under {histo_root}")
    return samples


def build_patient_index(samples):
    patients = {}
    for img_path, label, pid in samples:
        if pid not in patients:
            patients[pid] = {"label": label, "paths": []}
        else:
            if patients[pid]["label"] != label:
                raise RuntimeError(
                    f"Patient {pid} has conflicting labels: {patients[pid]['label']} vs {label}"
                )
        patients[pid]["paths"].append(img_path)
    return patients


def stratified_patient_split(patients, val_ratio=0.2, seed=42):
    random.seed(seed)
    by_label = {}
    for pid, info in patients.items():
        by_label.setdefault(info["label"], []).append(pid)

    train_ids, val_ids = set(), set()
    for label, pids in by_label.items():
        random.shuffle(pids)
        n_total = len(pids)
        n_val = max(1, int(n_total * val_ratio)) if n_total >= 5 else max(0, int(n_total * val_ratio))
        val_part = pids[:n_val]
        train_part = pids[n_val:]
        val_ids.update(val_part)
        train_ids.update(train_part)
    return train_ids, val_ids


def copy_split(patients, train_ids, val_ids, out_root: Path):
    for pid, info in patients.items():
        label = info["label"]
        subset = "train" if pid in train_ids else "val" if pid in val_ids else None
        if subset is None:
            continue
        for img_path in info["paths"]:
            dst_dir = out_root / subset / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, dst_dir / img_path.name)


def main():
    parser = argparse.ArgumentParser(description="Prepare BreaKHis 8-class patient-wise split")
    parser.add_argument("--src-root", type=str, required=True)
    parser.add_argument("--out-root", type=str, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src_root = Path(args.src_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()

    print(f"Source root: {src_root}")
    print(f"Output root: {out_root}")
    print(f"Validation ratio (by patient): {args.val_ratio}")

    samples = collect_images(src_root)
    print(f"Found {len(samples)} labeled images.")

    patients = build_patient_index(samples)
    print(f"Found {len(patients)} patients.")

    train_ids, val_ids = stratified_patient_split(patients, val_ratio=args.val_ratio, seed=args.seed)
    print(f"Train patients: {len(train_ids)}, Val patients: {len(val_ids)}")

    out_root.mkdir(parents=True, exist_ok=True)
    copy_split(patients, train_ids, val_ids, out_root)

    print("Done. ImageFolder structure created at:")
    print(out_root)


if __name__ == "__main__":
    main()

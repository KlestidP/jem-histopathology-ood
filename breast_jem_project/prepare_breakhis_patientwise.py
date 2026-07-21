import argparse
import random
import shutil
from pathlib import Path


def infer_label_from_path(path: Path) -> str | None:
    parts = [p.lower() for p in path.parts]
    if "benign" in parts:
        return "benign"
    if "malignant" in parts:
        return "malignant"
    return None


def extract_patient_id(path: Path) -> str:
    """
    Extract a patient ID from the filename.

    BreaKHis filenames typically look like:
      SOB_B_A-14-22549AB-400-001.png

    We treat the patient ID as everything before the last two '-' parts:
      -> 'SOB_B_A-14-22549AB'
    """

    stem = path.stem  # filename without extension
    parts = stem.split("-")
    if len(parts) > 2:
        # drop magnification + patch index
        patient_id = "-".join(parts[:-2])
    else:
        # fallback: whole stem
        patient_id = stem

    return patient_id



def collect_images(src_root: Path):
    histo_root = src_root / "histology_slides" / "breast"
    if not histo_root.is_dir():
        raise RuntimeError(f"Could not find histology_slides/breast inside {src_root}")

    samples = []
    for img_path in histo_root.rglob("*.png"):
        label = infer_label_from_path(img_path)
        if label is None:
            continue
        patient_id = extract_patient_id(img_path)
        samples.append((img_path, label, patient_id))

    if not samples:
        raise RuntimeError(f"No PNG images with labels found under {histo_root}")

    return samples


def build_patient_index(samples):
    """
    Group image paths by patient_id.
    Ensure each patient has a single label (benign or malignant).
    """
    patients = {}
    for img_path, label, patient_id in samples:
        if patient_id not in patients:
            patients[patient_id] = {"label": label, "paths": []}
        else:
            # sanity check: same label for same patient
            if patients[patient_id]["label"] != label:
                raise RuntimeError(
                    f"Patient {patient_id} has conflicting labels: "
                    f"{patients[patient_id]['label']} vs {label}"
                )
        patients[patient_id]["paths"].append(img_path)
    return patients


def stratified_patient_split(patients, val_ratio=0.2, seed=42):
    """
    Perform a stratified split over PATIENTS, not images.
    """
    random.seed(seed)

    # group patient IDs by label
    by_label = {}
    for pid, info in patients.items():
        by_label.setdefault(info["label"], []).append(pid)

    train_patients = set()
    val_patients = set()

    for label, pids in by_label.items():
        random.shuffle(pids)
        n_total = len(pids)
        n_val = int(n_total * val_ratio)
        val_ids = pids[:n_val]
        train_ids = pids[n_val:]

        val_patients.update(val_ids)
        train_patients.update(train_ids)

    return train_patients, val_patients


def copy_split(patients, train_ids, val_ids, out_root: Path):
    for pid, info in patients.items():
        label = info["label"]
        subset = "train" if pid in train_ids else "val" if pid in val_ids else None
        if subset is None:
            continue

        for img_path in info["paths"]:
            dst_dir = out_root / subset / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_path = dst_dir / img_path.name
            shutil.copy2(img_path, dst_path)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare BreaKHis binary classification with PATIENT-WISE split"
    )
    parser.add_argument(
        "--src-root",
        type=str,
        required=True,
        help="Path to extracted BreaKHis_v1 directory (where histology_slides/ lives)",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        required=True,
        help="Output directory for ImageFolder structure (train/ and val/ will be created)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Fraction of PATIENTS to use for validation (stratified by label)",
    )
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    src_root = Path(args.src_root).expanduser().resolve()
    out_root = Path(args.out_root).expanduser().resolve()

    print(f"Source root: {src_root}")
    print(f"Output root: {out_root}")
    print(f"Validation ratio (by patient): {args.val_ratio}")

    print("Collecting images...")
    samples = collect_images(src_root)
    print(f"Found {len(samples)} labeled images.")

    print("Building patient index...")
    patients = build_patient_index(samples)
    print(f"Found {len(patients)} patients.")

    print("Performing stratified patient-wise split...")
    train_ids, val_ids = stratified_patient_split(
        patients, val_ratio=args.val_ratio, seed=args.seed
    )
    print(f"Train patients: {len(train_ids)}, Val patients: {len(val_ids)}")

    print("Copying images to train/ and val/ ...")
    copy_split(patients, train_ids, val_ids, out_root)

    print("Done. ImageFolder structure created at:")
    print(out_root)


if __name__ == "__main__":
    main()

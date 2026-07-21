"""
Energy Margin Fine-Tuning for OOD Detection (Liu et al., 2020)

Fine-tunes a trained JEM checkpoint to improve energy-based OOD detection
by adding a squared hinge margin loss that separates ID and OOD energies.

This does NOT modify the original checkpoint. Creates a new fine-tuned model.
No SGLD sampling — pure supervised fine-tuning with real OOD data.

Usage:
    python finetune_ood.py \
        --checkpoint runs_phase5_jem_classweights/XXXX/best_model.pt \
        --data-root /path/to/breakhis_binary_patient \
        --ood-root /path/to/NCT-CRC-HE-100K \
        --output finetune_ood_results/run1 \
        --device cuda
"""

import argparse
import json
import math
import os
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm


# ----------------------
# Model (same as main.py)
# ----------------------
def apply_spectral_norm(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if name.endswith(".fc") or name == "fc":
                continue
            try:
                nn.utils.spectral_norm(module)
            except Exception:
                pass


class ResNetJEM(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = False,
                 use_spectral_norm: bool = False, aux_energy_head: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_feats = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_feats, num_classes)
        self.aux_energy_head = aux_energy_head

        if aux_energy_head:
            self.energy_head = nn.Sequential(
                nn.Linear(in_feats, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 1),
            )
            if use_spectral_norm:
                for module in self.energy_head.modules():
                    if isinstance(module, nn.Linear):
                        try:
                            nn.utils.spectral_norm(module)
                        except Exception:
                            pass

        if use_spectral_norm:
            apply_spectral_norm(self.backbone)

    def forward(self, x):
        return self.backbone(x)

    def features(self, x):
        b = self.backbone
        x = b.conv1(x)
        x = b.bn1(x)
        x = b.relu(x)
        x = b.maxpool(x)
        x = b.layer1(x)
        x = b.layer2(x)
        x = b.layer3(x)
        x = b.layer4(x)
        x = b.avgpool(x)
        return x.flatten(1)


# ----------------------
# Energy margin loss (Liu et al., 2020)
# ----------------------
def energy_margin_loss(logits_in, logits_ood, m_in=-10.0, m_out=-1.0):
    """Squared hinge energy margin loss.

    Pushes ID energy below m_in and OOD energy above m_out.
    E(x) = -logsumexp(f(x)), so lower energy = more in-distribution.
    """
    E_in = -torch.logsumexp(logits_in, dim=1)   # shape (B,)
    E_ood = -torch.logsumexp(logits_ood, dim=1)  # shape (B,)

    loss_in = torch.pow(F.relu(E_in - m_in), 2).mean()
    loss_ood = torch.pow(F.relu(m_out - E_ood), 2).mean()

    return loss_in + loss_ood, E_in.mean().item(), E_ood.mean().item()


# ----------------------
# OOD AUROC computation
# ----------------------
@torch.no_grad()
def compute_ood_auroc(model, id_loader, ood_loader, device, max_ood=5000):
    """Quick AUROC computation using energy scores."""
    model.eval()

    id_energies = []
    for x, _ in id_loader:
        x = x.to(device)
        logits = model(x)
        E = -torch.logsumexp(logits, dim=1)
        id_energies.append(E.cpu())
    id_energies = torch.cat(id_energies)

    ood_energies = []
    n = 0
    for x, _ in ood_loader:
        x = x.to(device)
        logits = model(x)
        E = -torch.logsumexp(logits, dim=1)
        ood_energies.append(E.cpu())
        n += x.size(0)
        if n >= max_ood:
            break
    ood_energies = torch.cat(ood_energies)[:max_ood]

    # AUROC: ID should have LOWER energy than OOD
    # Use negative energy as score (higher = more ID)
    scores = torch.cat([-id_energies, -ood_energies])
    labels = torch.cat([torch.ones(len(id_energies)), torch.zeros(len(ood_energies))])

    # Sort by score descending
    sorted_idx = scores.argsort(descending=True)
    labels_sorted = labels[sorted_idx]

    tp = labels_sorted.cumsum(0)
    fp = (1 - labels_sorted).cumsum(0)
    tpr = tp / labels_sorted.sum()
    fpr = fp / (1 - labels_sorted).sum()

    auroc = float(np.trapz(tpr.numpy(), fpr.numpy()))
    return auroc, id_energies.mean().item(), ood_energies.mean().item()


# ----------------------
# Evaluation
# ----------------------
@torch.no_grad()
def evaluate(model, loader, device, class_weight=None):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    all_preds = []
    all_targets = []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y, weight=class_weight)
        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(1)
        total_correct += (preds == y).sum().item()
        total += x.size(0)
        all_preds.append(preds.cpu())
        all_targets.append(y.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    acc = total_correct / total

    # Balanced accuracy
    n_classes = max(all_targets.max().item() + 1, 2)
    per_class_acc = []
    for c in range(n_classes):
        mask = all_targets == c
        if mask.sum() > 0:
            per_class_acc.append((all_preds[mask] == c).float().mean().item())
    bal_acc = np.mean(per_class_acc)

    return total_loss / total, acc, bal_acc


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = argparse.ArgumentParser(description="Energy margin OOD fine-tuning")
    parser.add_argument("--checkpoint", required=True, help="Path to trained JEM checkpoint")
    parser.add_argument("--data-root", required=True, help="BreaKHis patient-wise split root")
    parser.add_argument("--ood-root", required=True, help="OOD dataset root (e.g., NCT-CRC-HE-100K)")
    parser.add_argument("--output", default="finetune_ood_results", help="Output directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)

    # Fine-tuning hyperparameters
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5, help="Fine-tuning LR (10x lower than training)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--m-in", type=float, default=-10.0, help="ID energy margin (push below this)")
    parser.add_argument("--m-out", type=float, default=-1.0, help="OOD energy margin (push above this)")
    parser.add_argument("--lambda-ood", type=float, default=0.1, help="Weight of energy margin loss")
    parser.add_argument("--freeze-layers", action="store_true",
                        help="Freeze layers 1-3, only fine-tune layer4 + fc")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--class-weights", action="store_true")

    args = parser.parse_args()
    set_seed(args.seed)
    device = args.device

    os.makedirs(args.output, exist_ok=True)

    # Save config
    with open(os.path.join(args.output, "finetune_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # ---- Load checkpoint ----
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Detect spectral norm from checkpoint keys
    use_sn = any("weight_orig" in k for k in (ckpt.get("ema", ckpt.get("model", {}))).keys())
    num_classes = 2  # binary

    model = ResNetJEM(num_classes=num_classes, pretrained=False, use_spectral_norm=use_sn).to(device)

    # Load EMA weights if available
    if "ema" in ckpt:
        model.load_state_dict(ckpt["ema"], strict=True)
        print(f"Loaded EMA weights from {args.checkpoint}")
    elif "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=True)
        print(f"Loaded model weights from {args.checkpoint}")
    else:
        model.load_state_dict(ckpt, strict=True)
        print(f"Loaded state dict from {args.checkpoint}")

    print(f"  spectral_norm={use_sn}, num_classes={num_classes}")

    # ---- Optionally freeze early layers ----
    if args.freeze_layers:
        frozen = 0
        for name, param in model.named_parameters():
            if "layer4" not in name and "fc" not in name:
                param.requires_grad = False
                frozen += 1
        print(f"  Frozen {frozen} parameter groups (only layer4 + fc trainable)")

    # ---- Data ----
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    image_size = 224

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    val_tf = transforms.Compose([
        transforms.Resize(image_size + 32),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.ImageFolder(os.path.join(args.data_root, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(args.data_root, "val"), transform=val_tf)
    ood_ds = datasets.ImageFolder(args.ood_root, transform=val_tf)  # No augmentation for OOD

    print(f"  ID train: {len(train_ds)}, ID val: {len(val_ds)}, OOD: {len(ood_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    ood_loader = DataLoader(ood_ds, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True)

    # For quick OOD AUROC evaluation (subset)
    ood_eval_loader = DataLoader(ood_ds, batch_size=64, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True)

    # Class weights
    if args.class_weights:
        train_targets = [y for _, y in train_ds.samples]
        class_counts = torch.bincount(torch.tensor(train_targets), minlength=num_classes)
        cw = len(train_targets) / (num_classes * class_counts.float())
        class_weight_tensor = cw.to(device)
        print(f"  Class weights: {[f'{w:.3f}' for w in cw.tolist()]}")
    else:
        class_weight_tensor = None

    # ---- Optimizer (only trainable params) ----
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ---- Pre-fine-tuning evaluation ----
    print("\n--- Pre-fine-tuning ---")
    val_loss, val_acc, val_bal_acc = evaluate(model, val_loader, device, class_weight_tensor)
    ood_auroc, id_E, ood_E = compute_ood_auroc(model, val_loader, ood_eval_loader, device)
    print(f"  Val acc: {val_acc:.4f}, bal_acc: {val_bal_acc:.4f}")
    print(f"  Energy AUROC: {ood_auroc:.4f} (ID energy: {id_E:.2f}, OOD energy: {ood_E:.2f})")
    print(f"  Margins: m_in={args.m_in}, m_out={args.m_out}")

    best_val_acc = val_acc
    best_ood_auroc = ood_auroc
    best_epoch = 0
    results = []

    # ---- Fine-tuning loop ----
    print(f"\n--- Fine-tuning for {args.epochs} epochs (lambda_ood={args.lambda_ood}) ---")

    ood_iter = iter(ood_loader)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_clf = 0.0
        total_energy = 0.0
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        total_E_in = 0.0
        total_E_ood = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}", leave=False)
        for x_in, y in pbar:
            # Get OOD batch
            try:
                x_ood, _ = next(ood_iter)
            except StopIteration:
                ood_iter = iter(ood_loader)
                x_ood, _ = next(ood_iter)

            x_in, y = x_in.to(device), y.to(device)
            x_ood = x_ood.to(device)

            # Forward
            logits_in = model(x_in)
            logits_ood = model(x_ood)

            # Classification loss
            clf_loss = F.cross_entropy(logits_in, y, weight=class_weight_tensor,
                                       label_smoothing=args.label_smoothing)

            # Energy margin loss
            e_loss, e_in, e_ood = energy_margin_loss(
                logits_in, logits_ood, m_in=args.m_in, m_out=args.m_out
            )

            loss = clf_loss + args.lambda_ood * e_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            bs = x_in.size(0)
            total_clf += clf_loss.item() * bs
            total_energy += e_loss.item() * bs
            total_loss += loss.item() * bs
            total_correct += (logits_in.argmax(1) == y).sum().item()
            total_samples += bs
            total_E_in += e_in * bs
            total_E_ood += e_ood * bs

        scheduler.step()

        train_acc = total_correct / total_samples
        avg_clf = total_clf / total_samples
        avg_energy = total_energy / total_samples
        avg_E_in = total_E_in / total_samples
        avg_E_ood = total_E_ood / total_samples

        # Evaluate
        val_loss, val_acc, val_bal_acc = evaluate(model, val_loader, device, class_weight_tensor)
        ood_auroc, id_E_val, ood_E_val = compute_ood_auroc(model, val_loader, ood_eval_loader, device)

        print(f"Epoch {epoch:02d} | clf {avg_clf:.4f} energy {avg_energy:.4f} "
              f"train_acc {train_acc:.4f} | val_acc {val_acc:.4f} bal_acc {val_bal_acc:.4f} | "
              f"E_in {avg_E_in:.2f} E_ood {avg_E_ood:.2f} | OOD AUROC {ood_auroc:.4f}")

        epoch_result = {
            "epoch": epoch,
            "train_acc": train_acc,
            "clf_loss": avg_clf,
            "energy_loss": avg_energy,
            "val_acc": val_acc,
            "val_bal_acc": val_bal_acc,
            "ood_auroc": ood_auroc,
            "E_in_train": avg_E_in,
            "E_ood_train": avg_E_ood,
            "E_in_val": id_E_val,
            "E_ood_val": ood_E_val,
        }
        results.append(epoch_result)

        # Save best model (maintain accuracy while improving OOD)
        if val_acc >= best_val_acc - 0.005 and ood_auroc > best_ood_auroc:
            best_ood_auroc = ood_auroc
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_acc": val_acc,
                "val_bal_acc": val_bal_acc,
                "ood_auroc": ood_auroc,
                "args": vars(args),
            }, os.path.join(args.output, "best_model.pt"))
            print(f"  -> Saved best (AUROC={ood_auroc:.4f}, acc={val_acc:.4f})")

        # Early warning: accuracy collapsed
        if val_acc < best_val_acc - 0.02:
            print(f"  WARNING: accuracy dropped >2pp from best ({val_acc:.4f} vs {best_val_acc:.4f})")

    # ---- Summary ----
    print(f"\n{'='*60}")
    print(f"FINE-TUNING COMPLETE")
    print(f"{'='*60}")
    print(f"  Best epoch: {best_epoch}")
    print(f"  Best OOD AUROC: {best_ood_auroc:.4f}")
    print(f"  Val accuracy at best: {best_val_acc:.4f}")
    print(f"{'='*60}")

    # Save results
    with open(os.path.join(args.output, "finetune_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nOutputs saved to: {args.output}/")
    print(f"\nTo evaluate the fine-tuned model:")
    print(f"  python ood_eval.py --checkpoint {args.output}/best_model.pt "
          f"--id-root {args.data_root}/val --ood-root {args.ood_root} "
          f"--train-root {args.data_root}/train --batch-size 32 --num-workers 0 --device cuda "
          f"--output {args.output}/ood_eval")


if __name__ == "__main__":
    main()

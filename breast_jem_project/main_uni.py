"""UNI (ViT-L/16) + LoRA + LP-FT + JEM-SGLD + FEVER-OOD training entry point.

Separate from main.py on purpose: main.py owns the ResNet-18 + JEM + SN pipeline
that produced Experiments 1-12; this file runs the foundation-model scale-up
that supervisor requested (2026-04-21). Checkpoints written here are consumed
by uni_ood_eval.py (sibling of foundation_ood_eval.py).

HuggingFace prerequisites:
  1. Accept the UNI license at https://huggingface.co/MahmoodLab/UNI
  2. huggingface-cli login   (token with read access)

Usage (primary recipe, single run, ~30-34 GB on 48 GB GPU):
  python main_uni.py \
      --data-root /path/to/nct_crc_9class \
      --output-dir runs_nct9_uni_lora_jem \
      --stage1-epochs 5 --stage2-epochs 15 \
      --lora-r 32 --lora-alpha 64 \
      --sgld-steps 20 --sgld-step-size 0.5 \
      --lambda-px 1.0 --lambda-warmup-epochs 3 \
      --fever-ood --fever-weight 0.001 \
      --bf16 --seed 1

Design notes:
- LP-FT (Kumar et al. arXiv:2202.10054): stage 1 freezes trunk + LoRA, trains
  only the classifier head with CE. Stage 2 enables LoRA on last 6 blocks
  (QKV + proj + MLP), with JEM active and lambda warmed up 0 -> target over
  --lambda-warmup-epochs. This reduces backbone-direction gradient magnitude
  at stage 2 boundary, matching Kumar's feature-preservation argument.
- bf16 not fp16: SGLD's logsumexp and small-noise additions overflow/underflow
  in fp16; bf16's wider exponent range handles both. SGLD itself runs outside
  autocast (main.py precedent).
- SGLD step-size halved (1.0 -> 0.5) from the ResNet-18 setting: pretrained
  features need gentler perturbation.
- FEVER-OOD (Isaac-Medina et al., ICCV 2025): adds a penalty on the minimum
  singular value of the classifier head's weight matrix. Tiny extra term,
  directly attacks the FC null-space mechanism characterised in Exp 11/12.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


# -------------------------------------------------------------------------
# FEVER-OOD regularizer (Isaac-Medina et al., ICCV 2025).
# The ICCV 2025 paper penalizes a small minimum singular value of the
# penultimate FC weight W in R^{C x D}. Rationale: small sigma_min means
# a direction in feature space maps to near-zero in every logit, so OOD
# samples aligned with that direction produce uninformative scores.
#
# We use the hinge-on-threshold variant: penalty = max(0, sigma_target - sigma_min(W))^2.
# Bounded, smooth, and doesn't blow up when sigma_min >= sigma_target.
# With default sigma_target=0.1 and FEVER_WEIGHT=1e-3 the term contributes
# a couple of orders of magnitude less than CE at initialisation, and
# decays to zero once the classifier head is well-conditioned.
# -------------------------------------------------------------------------
def fever_ood_penalty(fc_weight: torch.Tensor,
                      sigma_target: float = 0.1) -> torch.Tensor:
    """Minimum-singular-value hinge penalty on a linear-layer weight matrix."""
    W = fc_weight.float()
    sigmas = torch.linalg.svdvals(W)
    sigma_min = sigmas.min()
    return torch.clamp(sigma_target - sigma_min, min=0.0).pow(2)


# -------------------------------------------------------------------------
# Model: UNI trunk (timm HF hub) + LoRA adapters on last 6 blocks + linear head.
# -------------------------------------------------------------------------
class UNIJEM(nn.Module):
    def __init__(self,
                 num_classes: int,
                 feature_dim: int = 1024,
                 lora_r: int = 32,
                 lora_alpha: int = 64,
                 lora_dropout: float = 0.05,
                 lora_last_n_blocks: int = 6,
                 total_blocks: int = 24):
        super().__init__()
        import timm
        from peft import LoraConfig, get_peft_model

        # timm returns pooled CLS feature when num_classes=0, dynamic_img_size
        # supports arbitrary input sizes without assertion errors.
        trunk = timm.create_model(
            "hf-hub:MahmoodLab/UNI",
            pretrained=True,
            init_values=1e-5,
            num_classes=0,
            dynamic_img_size=True,
        )

        target_modules = []
        start = total_blocks - lora_last_n_blocks
        for i in range(start, total_blocks):
            target_modules.extend([
                f"blocks.{i}.attn.qkv",
                f"blocks.{i}.attn.proj",
                f"blocks.{i}.mlp.fc1",
                f"blocks.{i}.mlp.fc2",
            ])

        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias="none",
        )
        self.trunk = get_peft_model(trunk, lora_config)
        self.fc = nn.Linear(feature_dim, num_classes)
        self.feature_dim = feature_dim
        self.lora_target_modules = target_modules

    def forward(self, x, return_features: bool = False):
        feat = self.trunk(x)        # [B, feature_dim]
        logits = self.fc(feat)      # [B, num_classes]
        if return_features:
            return logits, feat
        return logits

    def set_stage(self, stage: int):
        """Stage 1: head-only CE. Stage 2: LoRA + head CE + JEM + FEVER."""
        if stage == 1:
            for p in self.trunk.parameters():
                p.requires_grad = False
            for p in self.fc.parameters():
                p.requires_grad = True
        elif stage == 2:
            for n, p in self.trunk.named_parameters():
                p.requires_grad = ("lora_" in n)
            for p in self.fc.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown stage {stage}")

    def trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]


# -------------------------------------------------------------------------
# Replay buffer (same interface as main.py's ReplayBuffer, minimal reimpl).
# -------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, size: int, shape: tuple, device: str):
        self.size = size
        self.shape = shape
        self.storage = None
        self.n_filled = 0
        self.device = device

    def init_from_data(self, init_batch: torch.Tensor):
        self.storage = init_batch.detach().cpu().clone()
        # Pad up to size by repeat-tiling
        reps = math.ceil(self.size / init_batch.size(0))
        tiled = init_batch.detach().cpu().repeat(reps, 1, 1, 1)[: self.size]
        self.storage = tiled.clone()
        self.n_filled = self.size

    def sample(self, batch_size: int, init_from_data: torch.Tensor, reinit_prob: float):
        if self.storage is None or self.n_filled == 0:
            self.init_from_data(init_from_data)
        idx = torch.randint(0, self.size, (batch_size,))
        x = self.storage[idx].clone()
        # Random reinit from current batch
        n_reinit = int(batch_size * reinit_prob)
        if n_reinit > 0:
            reinit_src = init_from_data[torch.randint(0, init_from_data.size(0), (n_reinit,))].detach().cpu()
            x[:n_reinit] = reinit_src
        return x

    def update(self, x_new: torch.Tensor):
        x_cpu = x_new.detach().cpu()
        # Lazy-init on first call. sgld_sample's "first batch" branch
        # (storage is None) seeds x from batch_real without priming the
        # buffer, so the first update() call lands here with storage=None.
        if self.storage is None:
            self.init_from_data(x_cpu)
            return
        idx = torch.randint(0, self.size, (x_cpu.size(0),))
        self.storage[idx] = x_cpu


# -------------------------------------------------------------------------
# SGLD sampler (per-sample gradient clipping — the fixed variant from
# main.py post-audit). Runs in fp32 outside autocast.
# -------------------------------------------------------------------------
def sgld_sample(model, replay_buffer, batch_real, batch_size,
                step_size, n_steps, noise_scale,
                clamp_min, clamp_max, device, reinit_prob,
                max_grad_norm: float = 10.0):
    model.eval()
    if replay_buffer.storage is None or replay_buffer.n_filled == 0:
        x = batch_real.detach().clone()
        x = x + 0.03 * torch.randn_like(x)
    else:
        x = replay_buffer.sample(batch_size, init_from_data=batch_real,
                                 reinit_prob=reinit_prob)
        x = x + 0.01 * torch.randn_like(x)
    x = x.to(device).float()
    if clamp_min is not None and clamp_max is not None:
        x = torch.max(torch.min(x, clamp_max.to(device)), clamp_min.to(device))
    x.requires_grad_(True)

    for _ in range(n_steps):
        logits = model(x)
        energy = -torch.logsumexp(logits.float(), dim=1).sum()
        (grad_x,) = torch.autograd.grad(energy, x, retain_graph=False, create_graph=False)
        with torch.no_grad():
            grad_norm = grad_x.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1)
            factor = (max_grad_norm / (grad_norm + 1e-8)).clamp(max=1.0)
            grad_x = grad_x * factor
            x = x - 0.5 * step_size * grad_x + noise_scale * math.sqrt(step_size) * torch.randn_like(x)
            if clamp_min is not None and clamp_max is not None:
                x = torch.max(torch.min(x, clamp_max.to(device)), clamp_min.to(device))
        x.requires_grad_(True)

    x = x.detach()
    replay_buffer.update(x)
    return x


def compute_norm_bounds(mean, std):
    """Normalised-space clamp bounds for input pixels in [0, 1]."""
    mean_t = torch.tensor(mean).view(1, 3, 1, 1)
    std_t = torch.tensor(std).view(1, 3, 1, 1)
    lo = (0.0 - mean_t) / std_t
    hi = (1.0 - mean_t) / std_t
    return lo, hi


# -------------------------------------------------------------------------
# Dataset / transforms (UNI expects 224x224, ImageNet normalisation).
# -------------------------------------------------------------------------
UNI_MEAN = (0.485, 0.456, 0.406)
UNI_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, strong_aug: bool):
    train_tfm_list = [transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0))]
    if strong_aug:
        train_tfm_list += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        ]
    else:
        train_tfm_list += [transforms.RandomHorizontalFlip()]
    train_tfm_list += [transforms.ToTensor(), transforms.Normalize(UNI_MEAN, UNI_STD)]
    train_tfm = transforms.Compose(train_tfm_list)

    val_tfm = transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(UNI_MEAN, UNI_STD),
    ])
    return train_tfm, val_tfm


# -------------------------------------------------------------------------
# Evaluation: standard accuracy + balanced accuracy + macro F1.
# -------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    all_preds, all_targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        preds = logits.argmax(dim=1).cpu()
        all_preds.append(preds)
        all_targets.append(y)
    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    acc = float((preds == targets).mean())

    # balanced accuracy: mean per-class recall
    per_class_recall = []
    per_class_f1 = []
    for c in range(num_classes):
        mask = targets == c
        if mask.sum() == 0:
            per_class_recall.append(float("nan"))
            per_class_f1.append(float("nan"))
            continue
        tp = int(((preds == c) & mask).sum())
        fn = int(((preds != c) & mask).sum())
        fp = int(((preds == c) & (~mask)).sum())
        recall = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1 = 2 * prec * recall / max(1e-8, prec + recall)
        per_class_recall.append(recall)
        per_class_f1.append(f1)
    bal_acc = float(np.nanmean(per_class_recall))
    macro_f1 = float(np.nanmean(per_class_f1))
    return acc, bal_acc, macro_f1, per_class_f1


# -------------------------------------------------------------------------
# Training loop (stage 1 + stage 2).
# -------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="UNI + LoRA + LP-FT + JEM + FEVER-OOD")
    # Data
    p.add_argument("--data-root", type=str, required=True, help="ImageFolder root with train/ and val/")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=4, help="Effective batch = batch-size * grad-accum")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--strong-aug", action="store_true", default=True)
    # LP-FT schedule
    p.add_argument("--stage1-epochs", type=int, default=5, help="Head-only LP stage")
    p.add_argument("--stage2-epochs", type=int, default=15, help="LoRA + head FT stage with JEM")
    p.add_argument("--skip-stage1-ckpt", type=str, default=None,
                   help="Load head + (random) LoRA from this checkpoint and skip stage 1. "
                        "Use when resuming after a stage-2 crash so the 40-min LP stage isn't repeated.")
    p.add_argument("--stage1-lr", type=float, default=1e-3)
    p.add_argument("--stage2-head-lr", type=float, default=1e-4)
    p.add_argument("--stage2-lora-lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    # LoRA
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-last-n-blocks", type=int, default=6)
    # JEM / SGLD
    p.add_argument("--no-jem", action="store_true", help="Disable JEM term entirely")
    p.add_argument("--lambda-px", type=float, default=1.0, help="JEM generative-term weight at target")
    p.add_argument("--lambda-warmup-epochs", type=int, default=3, help="Linear warmup 0 -> lambda-px in stage 2")
    p.add_argument("--sgld-steps", type=int, default=20)
    p.add_argument("--sgld-step-size", type=float, default=0.5, help="Halved from the RN-18 setting; pretrained features need gentler SGLD")
    p.add_argument("--sgld-noise-scale", type=float, default=0.01)
    p.add_argument("--replay-buffer-size", type=int, default=10000)
    p.add_argument("--reinit-prob", type=float, default=0.05)
    # FEVER-OOD
    p.add_argument("--fever-ood", action="store_true")
    p.add_argument("--fever-weight", type=float, default=1e-3)
    p.add_argument("--fever-sigma-target", type=float, default=0.1)
    # Training
    p.add_argument("--bf16", action="store_true", help="Use bf16 AMP outside SGLD (recommended; fp16 underflows on SGLD noise)")
    p.add_argument("--output-dir", type=str, default="runs_uni")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--log-interval", type=int, default=20)
    return p.parse_args()


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = args.device
    run_name = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"[uni] output -> {out_dir}")

    # Data
    train_tfm, val_tfm = build_transforms(args.image_size, args.strong_aug)
    train_ds = datasets.ImageFolder(os.path.join(args.data_root, "train"), transform=train_tfm)
    val_ds = datasets.ImageFolder(os.path.join(args.data_root, "val"), transform=val_tfm)
    num_classes = len(train_ds.classes)
    print(f"[uni] classes: {train_ds.classes}  (K={num_classes})")
    print(f"[uni] train n={len(train_ds)}, val n={len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # Model
    model = UNIJEM(
        num_classes=num_classes,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_last_n_blocks=args.lora_last_n_blocks,
    ).to(device)
    trainable_stage2 = sum(p.numel() for p in model.trunk.parameters() if p.requires_grad) + sum(p.numel() for p in model.fc.parameters())
    total_trunk = sum(p.numel() for p in model.trunk.parameters())
    print(f"[uni] trunk total params = {total_trunk/1e6:.1f}M   trainable at stage 2 (LoRA+head) ≈ {trainable_stage2/1e6:.2f}M")

    # SGLD clamp bounds (normalised space)
    clamp_min, clamp_max = compute_norm_bounds(UNI_MEAN, UNI_STD)
    replay = ReplayBuffer(size=args.replay_buffer_size,
                          shape=(3, args.image_size, args.image_size),
                          device=device)

    amp_dtype = torch.bfloat16 if args.bf16 else torch.float32
    use_amp = args.bf16
    log = {"stage1": [], "stage2": []}
    best_bal_acc = -1.0
    best_epoch = -1
    best_path = out_dir / "best_model.pt"
    # Track stage-2 best separately because stage-2 val_bal_acc often
    # doesn't beat stage-1 (head-only) val_bal_acc — without a
    # stage-2-specific tracker, best_model.pt would remain the no-JEM
    # stage-1 checkpoint, defeating the purpose of OOD eval on the
    # JEM-trained model.
    best_stage2_bal_acc = -1.0
    best_stage2_epoch = -1
    best_stage2_path = out_dir / "best_stage2_model.pt"

    # ---------- Optional: resume head from prior stage-1 checkpoint ----------
    if args.skip_stage1_ckpt:
        print(f"[uni] resuming head from {args.skip_stage1_ckpt} (stage 1 will be skipped)")
        prior = torch.load(args.skip_stage1_ckpt, map_location="cpu", weights_only=False)
        prior_trunk_lora = prior["model"].get("trunk_lora_state", {})
        if prior_trunk_lora:
            trunk_state = model.trunk.state_dict()
            for k, v in prior_trunk_lora.items():
                if k in trunk_state:
                    trunk_state[k] = v
            model.trunk.load_state_dict(trunk_state, strict=False)
        model.fc.load_state_dict(prior["model"]["fc_state"])
        best_bal_acc = float(prior.get("val_bal_acc", -1.0))
        print(f"[uni] loaded head (prior val_bal={best_bal_acc:.4f}); skipping stage 1")

    # ---------- Stage 1: LP (head only, CE) ----------
    if args.stage1_epochs > 0 and not args.skip_stage1_ckpt:
        print(f"\n[uni] === STAGE 1 (LP, head only, {args.stage1_epochs} epochs) ===")
        model.set_stage(1)
        optim = torch.optim.AdamW(model.fc.parameters(),
                                  lr=args.stage1_lr, weight_decay=args.weight_decay)

        for ep in range(1, args.stage1_epochs + 1):
            model.train()
            running = 0.0
            seen = 0
            pbar = tqdm(train_loader, desc=f"S1 ep{ep}")
            for i, (x, y) in enumerate(pbar):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(x)
                    loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)
                loss_n = loss / args.grad_accum
                loss_n.backward()
                if (i + 1) % args.grad_accum == 0:
                    optim.step()
                    optim.zero_grad(set_to_none=True)
                running += loss.item() * x.size(0)
                seen += x.size(0)
                if i % args.log_interval == 0:
                    pbar.set_postfix(loss=f"{running/max(1,seen):.4f}")

            acc, bal, macro_f1, pcf1 = evaluate(model, val_loader, device, num_classes)
            print(f"[uni] S1 ep{ep}: train_loss={running/seen:.4f}  val_acc={acc:.4f}  val_bal={bal:.4f}  val_f1={macro_f1:.4f}")
            log["stage1"].append(dict(epoch=ep, train_loss=running/seen,
                                      val_acc=acc, val_bal_acc=bal, val_macro_f1=macro_f1))
            if bal > best_bal_acc:
                best_bal_acc = bal; best_epoch = ep
                torch.save(_make_ckpt(model, args, train_ds.classes, ep, acc, bal, macro_f1, pcf1, stage=1),
                           best_path)

    # ---------- Stage 2: FT (LoRA + head, CE + JEM + FEVER-OOD) ----------
    print(f"\n[uni] === STAGE 2 (LoRA+head, CE+JEM+FEVER, {args.stage2_epochs} epochs) ===")
    model.set_stage(2)
    lora_params = [p for n, p in model.trunk.named_parameters() if p.requires_grad]
    head_params = list(model.fc.parameters())
    optim = torch.optim.AdamW([
        {"params": lora_params, "lr": args.stage2_lora_lr},
        {"params": head_params, "lr": args.stage2_head_lr},
    ], weight_decay=args.weight_decay)

    jem_on = not args.no_jem
    for ep in range(1, args.stage2_epochs + 1):
        # Lambda warmup over first --lambda-warmup-epochs of stage 2
        if args.lambda_warmup_epochs > 0 and ep <= args.lambda_warmup_epochs:
            lam = args.lambda_px * (ep / args.lambda_warmup_epochs)
        else:
            lam = args.lambda_px

        model.train()
        running_ce = running_gen = running_fever = 0.0
        seen = 0
        posE_avg = negE_avg = 0.0
        n_neg = 0
        pbar = tqdm(train_loader, desc=f"S2 ep{ep} (λ={lam:.3f})")
        for i, (x, y) in enumerate(pbar):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            # ----- Classification term (bf16 OK) -----
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                ce_loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)
                loss = ce_loss
                # FEVER-OOD regularizer on classifier head weight
                if args.fever_ood:
                    fever = fever_ood_penalty(model.fc.weight, args.fever_sigma_target)
                    loss = loss + args.fever_weight * fever
                else:
                    fever = torch.zeros((), device=device)

            # ----- JEM generative term (fp32, outside autocast, main.py precedent) -----
            gen_loss_val = 0.0
            if jem_on and lam > 0.0:
                x_neg = sgld_sample(
                    model=model, replay_buffer=replay, batch_real=x,
                    batch_size=x.size(0),
                    step_size=args.sgld_step_size, n_steps=args.sgld_steps,
                    noise_scale=args.sgld_noise_scale,
                    clamp_min=clamp_min, clamp_max=clamp_max,
                    device=device, reinit_prob=args.reinit_prob,
                )
                model.train()
                # Fresh forward for the energy terms (fp32 on the differentiable branch)
                logits_id = model(x)
                logits_neg = model(x_neg)
                posE = -torch.logsumexp(logits_id.float(), dim=1).mean()
                negE = -torch.logsumexp(logits_neg.float(), dim=1).mean()
                gen_loss = posE - negE
                loss = loss + lam * gen_loss
                gen_loss_val = float(gen_loss.detach().item())
                posE_avg += float(posE.detach().item()) * x.size(0)
                negE_avg += float(negE.detach().item()) * x.size(0)
                n_neg += x.size(0)

            loss_n = loss / args.grad_accum
            loss_n.backward()
            if (i + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optim.step()
                optim.zero_grad(set_to_none=True)

            running_ce += float(ce_loss.detach().item()) * x.size(0)
            running_fever += float(fever.detach().item()) * x.size(0)
            running_gen += gen_loss_val * x.size(0)
            seen += x.size(0)
            if i % args.log_interval == 0:
                pbar.set_postfix(ce=f"{running_ce/seen:.4f}", gen=f"{running_gen/seen:.4f}",
                                 fever=f"{running_fever/seen:.4e}")

        acc, bal, macro_f1, pcf1 = evaluate(model, val_loader, device, num_classes)
        posE_log = posE_avg / max(1, n_neg); negE_log = negE_avg / max(1, n_neg)
        print(f"[uni] S2 ep{ep}: ce={running_ce/seen:.4f} gen={running_gen/seen:.4f} fever={running_fever/seen:.2e}"
              f"  posE={posE_log:.3f} negE={negE_log:.3f} gap={posE_log-negE_log:.3f}"
              f"  val_acc={acc:.4f} val_bal={bal:.4f} val_f1={macro_f1:.4f}")
        log["stage2"].append(dict(epoch=ep, lambda_px=lam,
                                  train_ce=running_ce/seen, train_gen=running_gen/seen,
                                  train_fever=running_fever/seen,
                                  posE=posE_log, negE=negE_log,
                                  val_acc=acc, val_bal_acc=bal, val_macro_f1=macro_f1))
        # Periodic checkpoint every 5 epochs (matches main.py convention)
        if ep % 5 == 0:
            torch.save(_make_ckpt(model, args, train_ds.classes, ep, acc, bal, macro_f1, pcf1, stage=2),
                       out_dir / f"ckpt_epoch_s2_{ep:03d}.pt")
        # Global best (across stages 1 + 2)
        if bal > best_bal_acc:
            best_bal_acc = bal; best_epoch = ep
            torch.save(_make_ckpt(model, args, train_ds.classes, ep, acc, bal, macro_f1, pcf1, stage=2),
                       best_path)
            print(f"  -> new global best (bal_acc={bal:.4f})")
        # Stage-2 best (separate file so OOD eval has the JEM-trained head
        # even if stage-2 never beats stage-1 on bal_acc)
        if bal > best_stage2_bal_acc:
            best_stage2_bal_acc = bal; best_stage2_epoch = ep
            torch.save(_make_ckpt(model, args, train_ds.classes, ep, acc, bal, macro_f1, pcf1, stage=2),
                       best_stage2_path)
            print(f"  -> new stage-2 best (bal_acc={bal:.4f}) -> {best_stage2_path.name}")

    with open(out_dir / "training_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(f"\n[uni] DONE.")
    print(f"[uni] global best:   bal_acc={best_bal_acc:.4f} @ ep{best_epoch}  -> {best_path}")
    print(f"[uni] stage-2 best:  bal_acc={best_stage2_bal_acc:.4f} @ ep{best_stage2_epoch}  -> {best_stage2_path}")
    print(f"\nNext step: OOD eval the STAGE-2 checkpoint (not best_model.pt) with")
    print(f"  python uni_ood_eval.py --checkpoint {best_stage2_path} \\")
    print(f"      --train-root {args.data_root}/train --id-val-root {args.data_root}/val \\")
    print(f"      --ood-root /path/to/lc25000_clean/lung --output {out_dir}/ood_lc25000_lung")


def _make_ckpt(model, args, classes, ep, acc, bal, macro_f1, pcf1, stage):
    return {
        "epoch": ep,
        "stage": stage,
        "model": {
            "trunk_lora_state": {k: v.detach().cpu() for k, v in model.trunk.state_dict().items() if "lora_" in k},
            "fc_state": {k: v.detach().cpu() for k, v in model.fc.state_dict().items()},
            "lora_target_modules": model.lora_target_modules,
            "feature_dim": model.feature_dim,
        },
        "classes": classes,
        "args": vars(args),
        "val_acc": acc,
        "val_bal_acc": bal,
        "val_macro_f1": macro_f1,
        "per_class_f1": pcf1,
    }


if __name__ == "__main__":
    main()

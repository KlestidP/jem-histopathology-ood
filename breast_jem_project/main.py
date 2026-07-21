import argparse
import csv
import json
import math
import os
import random
from collections import defaultdict
from datetime import datetime
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm


# ----------------------
# Macenko Stain Normalization (Macenko et al., 2009)
# Normalizes H&E stain appearance across histopathology images.
# Reference stain vectors from standard H&E slide.
# ----------------------
class MacenkoNormalize:
    """Macenko stain normalization as a torchvision-compatible transform.

    Operates on PIL Images. Decomposes optical density into H&E stain vectors
    using SVD, then maps to a reference stain matrix. Falls back to identity
    if the image is too bright or decomposition fails.
    """
    # Reference stain matrix (H&E) — rows are stain vectors in OD space
    REF_STAIN = np.array([[0.5626, 0.7201, 0.4062],
                          [0.2159, 0.8012, 0.5581]])
    REF_MAX_CONC = np.array([1.9705, 1.0308])

    def __init__(self, luminosity_threshold=0.8, regularizer=0.1):
        self.luminosity_threshold = luminosity_threshold
        self.regularizer = regularizer

    def __call__(self, img):
        """img: PIL Image (RGB). Returns PIL Image."""
        from PIL import Image
        arr = np.array(img, dtype=np.float64)
        h, w, c = arr.shape
        if c != 3:
            return img

        arr_flat = arr.reshape(-1, 3)

        # Convert to optical density
        arr_flat = np.clip(arr_flat, 1, 255)
        od = -np.log(arr_flat / 255.0)

        # Mask out background (low OD = bright pixels)
        od_thresh = 0.15
        mask = np.all(od > od_thresh, axis=1)
        if mask.sum() < 100:
            return img  # too few tissue pixels

        od_tissue = od[mask]

        # SVD to find principal stain directions
        try:
            _, _, Vt = np.linalg.svd(od_tissue, full_matrices=False)
        except np.linalg.LinAlgError:
            return img

        top2 = Vt[:2, :]  # first two right singular vectors

        # Project tissue OD onto the plane spanned by top2
        proj = od_tissue @ top2.T
        phi = np.arctan2(proj[:, 1], proj[:, 0])

        # Find the two extreme angles (stain vectors)
        p1 = np.percentile(phi, 1)
        p99 = np.percentile(phi, 99)

        v1 = top2[0] * np.cos(p1) + top2[1] * np.sin(p1)
        v2 = top2[0] * np.cos(p99) + top2[1] * np.sin(p99)

        # Ensure H stain comes first (hematoxylin is more blue)
        if v1[0] < v2[0]:
            stain_matrix = np.array([v1, v2])
        else:
            stain_matrix = np.array([v2, v1])

        # Normalize stain vectors
        norms = np.linalg.norm(stain_matrix, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-6, None)
        stain_matrix = stain_matrix / norms

        # Get concentrations
        try:
            conc = np.linalg.lstsq(stain_matrix.T, od.T, rcond=None)[0].T
        except np.linalg.LinAlgError:
            return img

        max_conc = np.percentile(conc[mask], 99, axis=0)
        max_conc = np.clip(max_conc, 1e-6, None)

        # Normalize concentrations
        conc = conc * (self.REF_MAX_CONC / max_conc)

        # Reconstruct with reference stain matrix
        od_norm = conc @ self.REF_STAIN
        result = 255.0 * np.exp(-od_norm)
        result = np.clip(result, 0, 255).reshape(h, w, 3).astype(np.uint8)

        return Image.fromarray(result)


# ----------------------
# SAM Optimizer (Foret et al., 2021)
# Sharpness-Aware Minimization seeks flatter minima for better generalization.
# ----------------------
class SAM(torch.optim.Optimizer):
    """Wraps any base optimizer with SAM (Sharpness-Aware Minimization).

    Two-step optimization:
      1. Ascend: perturb weights in the direction that maximizes loss (find sharp direction)
      2. Descend: compute gradient at perturbed point and step with base optimizer

    This finds parameters that lie in flat regions of the loss landscape,
    which correlates with better generalization and calibration.
    """

    def __init__(self, params, base_optimizer_cls, rho=0.05, **kwargs):
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        # Build the base optimizer over the same param groups
        self.base_optimizer = base_optimizer_cls(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self):
        """Perturb weights: w -> w + eps, where eps = rho * grad / ||grad||"""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale
                p.add_(e_w)  # climb to the local maximum
                self.state[p]["e_w"] = e_w

    @torch.no_grad()
    def second_step(self):
        """Restore weights and do the actual optimizer step."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.sub_(self.state[p]["e_w"])  # restore original weights
        self.base_optimizer.step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]),
            p=2,
        )
        return norm

    def zero_grad(self, set_to_none=False):
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict):
        self.base_optimizer.load_state_dict(state_dict)


# ----------------------
# EMA (for stabler eval)
# ----------------------
class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k in self.shadow:
            src = msd[k].detach()
            dst = self.shadow[k]
            if torch.is_floating_point(dst) and torch.is_floating_point(src):
                dst.mul_(self.decay).add_(src, alpha=1.0 - self.decay)
            else:
                dst.copy_(src)

    def copy_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=True)


# ----------------------
# Replay buffer for SGLD
# ----------------------
class ReplayBuffer:
    def __init__(self, max_size: int = 20000, device: str = "cuda"):
        self.max_size = max_size
        self.device = device
        self.storage: Optional[torch.Tensor] = None
        self.n_filled = 0
        self.ptr = 0

    def _maybe_init(self, shape):
        if self.storage is None:
            self.storage = torch.empty((self.max_size,) + tuple(shape), device=self.device)

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        self._maybe_init(x.shape[1:])
        b = x.size(0)
        if b >= self.max_size:
            self.storage.copy_(x[: self.max_size])
            self.n_filled = self.max_size
            self.ptr = 0
            return

        end = self.ptr + b
        if end <= self.max_size:
            self.storage[self.ptr : end].copy_(x)
        else:
            first = self.max_size - self.ptr
            self.storage[self.ptr :].copy_(x[:first])
            self.storage[: end % self.max_size].copy_(x[first:])

        self.ptr = end % self.max_size
        self.n_filled = min(self.max_size, self.n_filled + b)

    @torch.no_grad()
    def sample(self, batch_size: int, init_from_data: Optional[torch.Tensor] = None,
               reinit_prob: float = 0.05) -> torch.Tensor:
        if self.storage is None or self.n_filled == 0:
            if init_from_data is None:
                raise ValueError("ReplayBuffer empty and init_from_data not provided.")
            x = init_from_data.detach().clone()
            if x.size(0) != batch_size:
                idx = torch.randint(0, x.size(0), (batch_size,), device=x.device)
                x = x[idx]
            return x

        idx = torch.randint(0, self.n_filled, (batch_size,), device=self.device)
        x = self.storage[idx].detach().clone()

        if init_from_data is not None:
            reinit_mask = torch.rand(batch_size, device=self.device) < reinit_prob
            if reinit_mask.any():
                xr = init_from_data.detach().clone()
                if xr.size(0) != batch_size:
                    ridx = torch.randint(0, xr.size(0), (batch_size,), device=xr.device)
                    xr = xr[ridx]
                x[reinit_mask] = xr[reinit_mask]

        return x


# ----------------------
# Utilities
# ----------------------
def _clamp_per_channel_(x: torch.Tensor, cmin: torch.Tensor, cmax: torch.Tensor):
    for c in range(x.size(1)):
        x[:, c].clamp_(cmin[c].item(), cmax[c].item())


@torch.no_grad()
def _compute_norm_bounds(mean, std):
    mean_t = torch.tensor(mean)
    std_t = torch.tensor(std)
    cmin = (0.0 - mean_t) / std_t
    cmax = (1.0 - mean_t) / std_t
    return cmin, cmax


# ----------------------
# Focal loss (Lin et al., 2017)
# ----------------------
def apply_logit_norm(logits: torch.Tensor, tau: float) -> torch.Tensor:
    """LogitNorm (Wei et al., ICML 2022): normalise the logit vector to unit L2
    norm and rescale by 1/tau before the softmax/cross-entropy. This caps
    confidence and breaks the "logits-keep-growing" training pathology their
    paper identifies. A training-time modification orthogonal to ours, and a
    useful control for the "does any logit-manipulation preserve features?"
    question prompted by the audit.

    Args:
        logits: (B, K) raw pre-softmax logits
        tau:    temperature. Smaller tau -> sharper softmax. Default 0.04 per
                the ICML 2022 paper (their CIFAR setting).
    """
    norm = logits.norm(p=2, dim=1, keepdim=True).clamp(min=1e-7)
    return logits / norm / max(tau, 1e-7)


def focal_loss(logits, targets, alpha=None, gamma=2.0, label_smoothing=0.0):
    """Focal loss: down-weights easy examples, focuses on hard ones.

    Particularly effective for class imbalance — reduces the gradient
    contribution from well-classified (easy) majority-class examples.

    Args:
        logits: (B, C) raw logits
        targets: (B,) class indices
        alpha: per-class weights tensor (like class_weight in CE), or None
        gamma: focusing parameter. gamma=0 is standard CE. gamma=2 is typical.
        label_smoothing: label smoothing factor
    """
    ce_loss = F.cross_entropy(logits, targets, weight=alpha, reduction='none',
                               label_smoothing=label_smoothing)
    probs = F.softmax(logits, dim=1)
    p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    focal_weight = (1.0 - p_t) ** gamma
    return (focal_weight * ce_loss).mean()


# ----------------------
# Spectral normalization helper
# ----------------------
def apply_spectral_norm(model: nn.Module):
    """Apply spectral normalization to all Conv2d and Linear layers (except final fc).
    This is critical for stable energy-based training (Grathwohl et al., 2020)."""
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            # Skip the final classifier head — SN there hurts classification
            if name.endswith(".fc") or name == "fc":
                continue
            try:
                nn.utils.spectral_norm(module)
            except Exception:
                pass


# ----------------------
# SGLD sampler (JEM)
# ----------------------
def sgld_sample(
    model: nn.Module,
    replay_buffer: ReplayBuffer,
    batch_real: torch.Tensor,
    batch_size: int,
    step_size: float = 1.0,
    n_steps: int = 20,
    noise_scale: float = 0.01,
    clamp_min: Optional[torch.Tensor] = None,
    clamp_max: Optional[torch.Tensor] = None,
    device: str = "cuda",
    reinit_prob: float = 0.05,
) -> torch.Tensor:
    """
    SGLD sampler over x using E(x) = -logsumexp(f(x)).

    Uses proper Langevin dynamics:
        x <- x - (step_size/2) * grad_E(x) + sqrt(step_size) * noise_scale * N(0,1)

    Note: we descend energy (towards low-energy regions) for negative samples,
    matching the JEM paper formulation where negatives should have low energy
    that gets pushed up by the contrastive loss.
    """
    model.eval()

    # Initialize from replay or from real batch
    if replay_buffer.storage is None or replay_buffer.n_filled == 0:
        x = batch_real.detach().clone()
        x = x + 0.03 * torch.randn_like(x)
    else:
        x = replay_buffer.sample(batch_size, init_from_data=batch_real,
                                  reinit_prob=reinit_prob)
        x = x + 0.01 * torch.randn_like(x)

    x = x.to(device)
    if clamp_min is not None and clamp_max is not None:
        _clamp_per_channel_(x, clamp_min, clamp_max)

    x.requires_grad_(True)

    for _ in range(n_steps):
        logits = model(x)
        energy = -torch.logsumexp(logits, dim=1).sum()
        (grad_x,) = torch.autograd.grad(energy, x, retain_graph=False, create_graph=False)

        with torch.no_grad():
            # Per-sample gradient clipping at max_norm = 10 (standard grad-norm clipping).
            # Historical note: prior revisions used
            #     grad_x / (grad_norm + eps).clamp(max=1.0) * grad_norm.clamp(max=10.0)
            # which *amplifies* grads of norm in (1, 10] by their own norm (up to 10x)
            # instead of clipping them. All runs in Experiments 10/11/12 were trained
            # with that inflating variant. This expression is the correct clip.
            max_grad_norm = 10.0
            grad_norm = grad_x.flatten(1).norm(dim=1, keepdim=True).unsqueeze(-1).unsqueeze(-1)
            factor = (max_grad_norm / (grad_norm + 1e-8)).clamp(max=1.0)
            grad_x = grad_x * factor

            # Langevin step: descend energy landscape
            x = x - 0.5 * step_size * grad_x + noise_scale * math.sqrt(step_size) * torch.randn_like(x)

            if clamp_min is not None and clamp_max is not None:
                _clamp_per_channel_(x, clamp_min, clamp_max)

        x.requires_grad_(True)

    x = x.detach()
    replay_buffer.update(x)
    return x


# ---------------
# Model: ResNet18 with optional spectral norm and auxiliary energy head
# ---------------
class ResNetJEM(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = False,
                 use_spectral_norm: bool = False, aux_energy_head: bool = False,
                 dropout: float = 0.0):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_feats = self.backbone.fc.in_features  # 512 for ResNet18
        self.backbone.fc = nn.Linear(in_feats, num_classes)
        self.aux_energy_head = aux_energy_head
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        # Auxiliary energy head: maps 512-dim features to scalar energy
        # This decouples OOD detection from the K-class classifier logits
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

    def forward(self, x, return_features: bool = False):
        if return_features or self.aux_energy_head:
            # Extract features before the FC layer
            feat = self.backbone.conv1(x)
            feat = self.backbone.bn1(feat)
            feat = self.backbone.relu(feat)
            feat = self.backbone.maxpool(feat)
            feat = self.backbone.layer1(feat)
            feat = self.backbone.layer2(feat)
            feat = self.backbone.layer3(feat)
            feat = self.backbone.layer4(feat)
            feat = self.backbone.avgpool(feat)
            feat = torch.flatten(feat, 1)  # (B, 512)
            feat_dropped = self.drop(feat)
            logits = self.backbone.fc(feat_dropped)

            if return_features:
                return logits, feat  # return pre-dropout features for KNN/VOS
            return logits
        # Standard path: inject dropout between avgpool and fc
        feat = self.backbone.conv1(x)
        feat = self.backbone.bn1(feat)
        feat = self.backbone.relu(feat)
        feat = self.backbone.maxpool(feat)
        feat = self.backbone.layer1(feat)
        feat = self.backbone.layer2(feat)
        feat = self.backbone.layer3(feat)
        feat = self.backbone.layer4(feat)
        feat = self.backbone.avgpool(feat)
        feat = torch.flatten(feat, 1)
        feat = self.drop(feat)
        return self.backbone.fc(feat)

    def energy_score(self, x):
        """Compute energy score using auxiliary head (if available) or logsumexp."""
        if self.aux_energy_head:
            logits, feat = self.forward(x, return_features=True)
            aux_energy = self.energy_head(feat).squeeze(-1)  # (B,)
            return aux_energy, logits
        else:
            logits = self.forward(x)
            energy = -torch.logsumexp(logits, dim=1)
            return energy, logits


# ----------------------
# VOS: Virtual Outlier Synthesis (Du et al., ICLR 2022)
# Estimates class-conditional Gaussians in feature space, then samples
# virtual outliers from low-likelihood regions for energy margin training.
# ----------------------
class VirtualOutlierSynthesizer:
    def __init__(self, feat_dim: int, num_classes: int, queue_size: int = 1000,
                 start_epoch: int = 5, sample_from: str = "low_likelihood"):
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.queue_size = queue_size
        self.start_epoch = start_epoch
        self.sample_from = sample_from

        # Per-class feature queues
        self.queues = [[] for _ in range(num_classes)]
        self.ready = False

    def update(self, features: torch.Tensor, labels: torch.Tensor):
        """Add features to per-class queues."""
        features = features.detach().cpu()
        labels = labels.detach().cpu()
        for cls in range(self.num_classes):
            mask = labels == cls
            if mask.any():
                self.queues[cls].extend(features[mask].unbind(0))
                # Keep queue bounded
                if len(self.queues[cls]) > self.queue_size:
                    self.queues[cls] = self.queues[cls][-self.queue_size:]

    def fit(self):
        """Estimate class-conditional Gaussians from queues."""
        self.means = []
        self.covs = []
        for cls in range(self.num_classes):
            if len(self.queues[cls]) < self.feat_dim + 1:
                return False  # Not enough samples yet
            feats = torch.stack(self.queues[cls][-self.queue_size:])
            self.means.append(feats.mean(0))
            # Regularized covariance
            centered = feats - feats.mean(0, keepdim=True)
            cov = (centered.T @ centered) / (len(feats) - 1)
            cov += 1e-4 * torch.eye(self.feat_dim)  # regularization
            self.covs.append(cov)
        self.ready = True
        return True

    def sample(self, n_samples: int, device: str) -> torch.Tensor:
        """Sample virtual outliers from low-likelihood regions of the fitted Gaussians."""
        if not self.ready:
            return None

        outliers = []
        per_class = n_samples // self.num_classes
        for cls in range(self.num_classes):
            mean = self.means[cls].to(device)
            cov = self.covs[cls].to(device)

            # Sample from the Gaussian
            try:
                dist = torch.distributions.MultivariateNormal(mean, cov)
            except Exception:
                # Fallback: diagonal covariance
                dist = torch.distributions.MultivariateNormal(
                    mean, torch.diag(torch.diag(cov)))

            samples = dist.sample((per_class * 4,))  # oversample
            log_probs = dist.log_prob(samples)

            # Keep low-likelihood samples (outliers)
            threshold = torch.quantile(log_probs, 0.25)  # bottom 25%
            mask = log_probs < threshold
            if mask.sum() >= per_class:
                outliers.append(samples[mask][:per_class])
            else:
                outliers.append(samples[:per_class])

        return torch.cat(outliers, dim=0)


# ----------------------
# Cosine annealing with linear warmup
# ----------------------
class CosineWarmupScheduler:
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.01):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]
        self.step_count = 0

    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            # Linear warmup
            scale = self.step_count / max(1, self.warmup_steps)
        else:
            # Cosine decay
            progress = (self.step_count - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            scale = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg["lr"] = base_lr * scale

    def get_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


# ----------------------
# Train / Eval
# ----------------------
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    device: str,
    jem: bool,
    st_jem: bool,
    sgld_mult: int,
    replay_buffer: Optional[ReplayBuffer],
    lambda_px: float,
    sgld_steps: int,
    sgld_step_size: float,
    sgld_noise_scale: float,
    clamp_min: Optional[torch.Tensor],
    clamp_max: Optional[torch.Tensor],
    ema: Optional[EMA] = None,
    label_smoothing: float = 0.0,
    use_amp: bool = False,
    log_interval: int = 50,
    reinit_prob: float = 0.05,
    class_weight: Optional[torch.Tensor] = None,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    use_sam: bool = False,
    vos: Optional["VirtualOutlierSynthesizer"] = None,
    lambda_vos: float = 0.0,
    mixup_alpha: float = 0.0,
    logit_norm: bool = False,
    logit_norm_tau: float = 0.04,
):
    model.train()
    total_loss = 0.0
    total_clf = 0.0
    total_correct = 0
    total_samples = 0

    total_posE = 0.0
    total_negE = 0.0
    total_gen = 0.0
    total_vos_loss = 0.0
    n_neg = 0
    n_gen = 0
    n_vos = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for batch_idx, (x, y) in enumerate(pbar):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        batch_size = x.size(0)

        optimizer.zero_grad(set_to_none=True)

        # MixUp: interpolate pairs of samples for regularization
        mixup_lam = 1.0
        y_b = y
        if mixup_alpha > 0:
            mixup_lam = np.random.beta(mixup_alpha, mixup_alpha)
            idx = torch.randperm(batch_size, device=x.device)
            x = mixup_lam * x + (1 - mixup_lam) * x[idx]
            y_b = y[idx]

        with autocast(enabled=use_amp):
            # Get features if VOS or aux energy head is active
            need_features = (vos is not None) or getattr(model, 'aux_energy_head', False)
            if need_features:
                logits, features = model(x, return_features=True)
            else:
                logits = model(x)
                features = None

            # LogitNorm: normalise logits to unit L2 norm + temp before loss.
            # Note: raw `logits` is preserved for energy/SGLD/evaluation; only
            # the classification loss uses the normalised version. This matches
            # Wei et al. (ICML 2022) who keep the raw logits for inference.
            cls_logits = apply_logit_norm(logits, logit_norm_tau) if logit_norm else logits

            if use_focal_loss:
                clf_loss = focal_loss(cls_logits, y, alpha=class_weight,
                                      gamma=focal_gamma,
                                      label_smoothing=label_smoothing)
                if mixup_alpha > 0:
                    clf_loss2 = focal_loss(cls_logits, y_b, alpha=class_weight,
                                           gamma=focal_gamma,
                                           label_smoothing=label_smoothing)
                    clf_loss = mixup_lam * clf_loss + (1 - mixup_lam) * clf_loss2
            else:
                if mixup_alpha > 0:
                    clf_loss = mixup_lam * F.cross_entropy(cls_logits, y, weight=class_weight,
                                                            label_smoothing=label_smoothing) \
                             + (1 - mixup_lam) * F.cross_entropy(cls_logits, y_b, weight=class_weight,
                                                                   label_smoothing=label_smoothing)
                else:
                    clf_loss = F.cross_entropy(cls_logits, y, weight=class_weight,
                                               label_smoothing=label_smoothing)

            # Energy regularization on logits for stability
            energy_reg = 1e-4 * (logits**2).mean()

            # Energy on data
            raw_pos_energy = -torch.logsumexp(logits, dim=1).mean()
            pos_energy = torch.clamp(raw_pos_energy, -20.0, 20.0)

            loss = clf_loss + energy_reg

            # VOS: update feature queues and compute energy margin loss
            vos_loss_val = 0.0
            if vos is not None and features is not None:
                vos.update(features, y)

                if lambda_vos > 0.0 and vos.ready:
                    virtual_outliers = vos.sample(batch_size, device)
                    if virtual_outliers is not None:
                        if getattr(model, 'aux_energy_head', False):
                            # Use auxiliary energy head for energy scores
                            id_energy = model.energy_head(features).squeeze(-1)
                            ood_energy = model.energy_head(virtual_outliers).squeeze(-1)
                        else:
                            # Use logsumexp energy (fallback)
                            id_energy = -torch.logsumexp(logits, dim=1)
                            # Virtual outliers are features, need to pass through FC only
                            ood_logits = model.backbone.fc(virtual_outliers)
                            ood_energy = -torch.logsumexp(ood_logits, dim=1)

                        # Energy margin loss: ID energy should be low, OOD energy high
                        # Using hinge loss with soft margins
                        e_in_loss = torch.relu(id_energy - (-3.0)).pow(2).mean()
                        e_ood_loss = torch.relu((-0.5) - ood_energy).pow(2).mean()
                        vos_loss = lambda_vos * (e_in_loss + e_ood_loss)
                        loss = loss + vos_loss
                        vos_loss_val = vos_loss.item()

        gen_loss_val = 0.0
        neg_energy = None

        # JEM / ST-JEM generative term (outside AMP for SGLD stability)
        if jem and lambda_px > 0.0 and replay_buffer is not None:
            neg_batches = []
            for _ in range(max(1, int(sgld_mult))):
                neg_batches.append(
                    sgld_sample(
                        model=model,
                        replay_buffer=replay_buffer,
                        batch_real=x,
                        batch_size=batch_size,
                        step_size=sgld_step_size,
                        n_steps=sgld_steps,
                        noise_scale=sgld_noise_scale,
                        clamp_min=clamp_min,
                        clamp_max=clamp_max,
                        device=device,
                        reinit_prob=reinit_prob,
                    )
                )
            x_neg = torch.cat(neg_batches, dim=0)

            model.train()  # Back to train mode after SGLD eval

            if st_jem:
                x_all = torch.cat([x, x_neg], dim=0)
                logits_all = model(x_all)

                scores = logits_all[:, y].transpose(0, 1)
                idx = torch.arange(batch_size, device=device)
                pos_scores = scores[idx, idx]
                logZ = torch.logsumexp(scores, dim=1)
                px_loss = -(pos_scores - logZ).mean()

                gen_loss = lambda_px * px_loss
                loss = loss + gen_loss
                gen_loss_val = gen_loss.item()

                with torch.no_grad():
                    raw_neg_energy = -torch.logsumexp(model(x_neg), dim=1).mean()
                    neg_energy = torch.clamp(raw_neg_energy, -20.0, 20.0)
            else:
                logits_neg = model(x_neg)
                raw_neg_energy = -torch.logsumexp(logits_neg, dim=1).mean()
                neg_energy = torch.clamp(raw_neg_energy, -20.0, 20.0)

                gen_loss = lambda_px * (pos_energy - neg_energy)
                loss = loss + gen_loss
                gen_loss_val = gen_loss.item()

        if use_sam and not use_amp:
            # SAM two-step: first backward for perturbation, second for actual step
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.first_step()  # perturb weights
            optimizer.zero_grad(set_to_none=True)

            # Second forward pass at perturbed weights (classification only, skip SGLD)
            logits2 = model(x)
            cls_logits2 = apply_logit_norm(logits2, logit_norm_tau) if logit_norm else logits2
            if use_focal_loss:
                loss2 = focal_loss(cls_logits2, y, alpha=class_weight,
                                   gamma=focal_gamma, label_smoothing=label_smoothing)
            else:
                loss2 = F.cross_entropy(cls_logits2, y, weight=class_weight,
                                        label_smoothing=label_smoothing)
            loss2 = loss2 + 1e-4 * (logits2**2).mean()  # energy reg
            loss2.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.second_step()  # restore weights and step
        elif use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        if ema is not None:
            ema.update(model)

        total_loss += loss.item() * batch_size
        total_clf += clf_loss.item() * batch_size
        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_samples += batch_size
        total_posE += pos_energy.item() * batch_size

        if neg_energy is not None:
            total_negE += neg_energy.item() * batch_size
            n_neg += batch_size

        if gen_loss_val != 0.0:
            total_gen += gen_loss_val * batch_size
            n_gen += batch_size

        if vos_loss_val != 0.0:
            total_vos_loss += vos_loss_val * batch_size
            n_vos += batch_size

        if (batch_idx + 1) % log_interval == 0:
            pbar.set_postfix(
                loss=total_loss / total_samples,
                clf=total_clf / total_samples,
                acc=total_correct / total_samples,
                gen=gen_loss_val,
            )

    train_loss = total_loss / total_samples
    train_clf = total_clf / total_samples
    train_acc = total_correct / total_samples
    train_posE = total_posE / total_samples
    train_negE = (total_negE / n_neg) if n_neg > 0 else float("nan")
    train_gen = (total_gen / n_gen) if n_gen > 0 else 0.0

    return train_loss, train_clf, train_acc, train_posE, train_negE, train_gen


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str, num_classes: int):
    """Evaluate with accuracy, balanced accuracy, and per-class F1."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    total_posE = 0.0

    # Per-class tracking for balanced accuracy and F1
    all_preds = []
    all_labels = []

    pbar = tqdm(loader, desc="Eval", leave=False)
    for x, y in pbar:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)

        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_samples += x.size(0)
        total_loss += loss.item() * x.size(0)

        raw_pos_energy = -torch.logsumexp(logits, dim=1).mean()
        pos_energy = torch.clamp(raw_pos_energy, -20.0, 20.0)
        total_posE += pos_energy.item() * x.size(0)

        all_preds.append(preds.cpu())
        all_labels.append(y.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    # Balanced accuracy: mean of per-class recall
    per_class_correct = torch.zeros(num_classes)
    per_class_total = torch.zeros(num_classes)
    for c in range(num_classes):
        mask = all_labels == c
        per_class_total[c] = mask.sum().item()
        if per_class_total[c] > 0:
            per_class_correct[c] = (all_preds[mask] == c).sum().item()

    per_class_recall = per_class_correct / per_class_total.clamp(min=1)
    balanced_acc = per_class_recall.mean().item()

    # Per-class F1
    per_class_f1 = torch.zeros(num_classes)
    for c in range(num_classes):
        tp = ((all_preds == c) & (all_labels == c)).sum().float()
        fp = ((all_preds == c) & (all_labels != c)).sum().float()
        fn = ((all_preds != c) & (all_labels == c)).sum().float()
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        per_class_f1[c] = 2 * precision * recall / (precision + recall + 1e-8)

    macro_f1 = per_class_f1.mean().item()

    val_loss = total_loss / total_samples
    val_acc = total_correct / total_samples
    val_posE = total_posE / total_samples

    return val_loss, val_acc, val_posE, balanced_acc, macro_f1, per_class_f1.tolist()


# ----------------------
# CSV logger
# ----------------------
def write_csv_header(path: str):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "epoch",
                "train_loss",
                "train_clf",
                "train_acc",
                "train_posE",
                "train_negE",
                "train_gen",
                "val_loss",
                "val_acc",
                "val_posE",
                "val_bal_acc",
                "val_macro_f1",
                "lambda_px_used",
                "lr",
            ]
        )


def append_csv_row(path: str, row: list):
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        w.writerow(row)


# ----------------------
# Main
# ----------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Breast Imaging JEM (PyTorch)")

    parser.add_argument("--data-root", type=str, required=True, help="Root folder containing train/ and val/")
    parser.add_argument("--image-size", type=int, default=224, help="Image size (square)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr-scale", type=float, default=0.1,
                        help="Scale factor for backbone LR relative to head LR (only with --pretrained)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)

    # JEM args
    parser.add_argument("--no-jem", action="store_true", help="Disable JEM term (pure classifier)")
    parser.add_argument("--lambda-px", type=float, default=0.005, help="Weight of p(x) energy term")
    parser.add_argument("--warmup-epochs", type=int, default=0,
                        help="Epochs to train classifier only before enabling JEM term.")
    parser.add_argument("--lambda-warmup-epochs", type=int, default=5,
                        help="Epochs over which to linearly ramp lambda_px from 0 to full value. "
                             "Prevents energy instability at the start of JEM training.")
    parser.add_argument("--sgld-steps", type=int, default=20)
    parser.add_argument("--sgld-step-size", type=float, default=1.0)
    parser.add_argument("--sgld-noise-scale", type=float, default=0.01)
    parser.add_argument("--replay-buffer-size", type=int, default=20000)
    parser.add_argument("--reinit-prob", type=float, default=0.05,
                        help="Probability of re-initializing a replay buffer sample from real data")

    # ST-JEM
    parser.add_argument("--st-jem", action="store_true",
                        help="Use stabilized ST-JEM loss instead of classic energy-difference JEM term")
    parser.add_argument("--sgld-mult", type=int, default=1,
                        help="How many SGLD negative batches per iteration (negatives = sgld_mult * batch_size)")

    # Stability & regularization
    parser.add_argument("--ema-decay", type=float, default=0.999,
                        help="EMA decay for eval model. 0 disables EMA.")
    parser.add_argument("--spectral-norm", action="store_true",
                        help="Apply spectral normalization to conv/linear layers (recommended for JEM)")
    parser.add_argument("--label-smoothing", type=float, default=0.05,
                        help="Label smoothing for cross-entropy loss")

    # LR schedule
    parser.add_argument("--lr-warmup-epochs", type=int, default=3,
                        help="Number of epochs for linear LR warmup")
    parser.add_argument("--min-lr-ratio", type=float, default=0.01,
                        help="Minimum LR as fraction of initial LR (for cosine schedule)")

    # Training reliability
    parser.add_argument("--early-stop", type=int, default=15,
                        help="Early stopping patience in epochs. 0 disables.")
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision training")

    # Augmentation
    parser.add_argument("--strong-aug", action="store_true",
                        help="Use strong histopathology augmentation (recommended)")
    parser.add_argument("--stain-norm", action="store_true",
                        help="Apply Macenko stain normalization before augmentation (histopathology-specific)")

    parser.add_argument("--pretrained", action="store_true", help="Use ImageNet-pretrained ResNet18")
    parser.add_argument("--class-weights", action="store_true",
        help="Use inverse-frequency class weights in cross-entropy loss")
    parser.add_argument("--balanced-sampling", action="store_true",
        help="Use WeightedRandomSampler to oversample minority class per batch")
    parser.add_argument("--focal-loss", action="store_true",
        help="Use focal loss instead of cross-entropy (Lin et al., 2017)")
    parser.add_argument("--focal-gamma", type=float, default=2.0,
        help="Focal loss gamma (focusing parameter). 0=standard CE, 2=typical.")

    # Anti-overfitting for multi-class
    parser.add_argument("--dropout", type=float, default=0.0,
        help="Dropout rate before FC layer (0=disabled, 0.3-0.5 recommended for 8-class)")
    parser.add_argument("--class-weight-power", type=float, default=1.0,
        help="Exponent for class weights: w^power. 1.0=inverse freq (default), "
             "0.5=sqrt (softer), 0.0=uniform. Only used with --class-weights.")
    parser.add_argument("--mixup-alpha", type=float, default=0.0,
        help="MixUp alpha parameter. 0=disabled, 0.2=typical. "
             "Interpolates training samples for regularization (Zhang et al., 2018).")

    # LogitNorm (Wei et al., ICML 2022)
    parser.add_argument("--logit-norm", action="store_true",
        help="Apply LogitNorm to the classification loss (Wei et al., ICML 2022). "
             "Normalises the logit vector to unit L2 norm + rescales by 1/tau before "
             "cross-entropy. Caps confidence; orthogonal to JEM's SGLD. Useful as a "
             "control for the 'does any logit-manipulation preserve features?' question.")
    parser.add_argument("--logit-norm-tau", type=float, default=0.04,
        help="LogitNorm temperature (default 0.04 per Wei et al. 2022 CIFAR setting).")

    # SAM optimizer
    parser.add_argument("--sam", action="store_true",
        help="Use SAM (Sharpness-Aware Minimization) optimizer for flatter minima")
    parser.add_argument("--sam-rho", type=float, default=0.05,
        help="SAM perturbation radius (default 0.05)")

    # Auxiliary energy head (decouples OOD energy from K-class logits)
    parser.add_argument("--aux-energy-head", action="store_true",
        help="Add auxiliary MLP energy head for OOD detection (decouples from K=2 logits)")

    # VOS: Virtual Outlier Synthesis (Du et al., ICLR 2022)
    parser.add_argument("--vos", action="store_true",
        help="Enable Virtual Outlier Synthesis for energy-based OOD training")
    parser.add_argument("--lambda-vos", type=float, default=0.1,
        help="Weight of VOS energy margin loss")
    parser.add_argument("--vos-start-epoch", type=int, default=5,
        help="Epoch to start VOS sampling (needs feature queue to fill first)")

    parser.add_argument("--output-dir", type=str, default="runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    args = parse_args()
    set_seed(args.seed)

    device = args.device
    os.makedirs(args.output_dir, exist_ok=True)
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    # Save args for reproducibility
    with open(os.path.join(out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # Data transforms
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    # Optional stain normalization (first transform, operates on PIL)
    stain_prefix = [MacenkoNormalize()] if getattr(args, 'stain_norm', False) else []

    if args.strong_aug:
        train_tf = transforms.Compose(
            stain_prefix + [
                transforms.RandomResizedCrop(args.image_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
                transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
            ]
        )
    else:
        train_tf = transforms.Compose(
            stain_prefix + [
                transforms.Resize((args.image_size, args.image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    val_tf = transforms.Compose(
        stain_prefix + [
            transforms.Resize(args.image_size + 32),
            transforms.CenterCrop(args.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    train_dir = os.path.join(args.data_root, "train")
    val_dir = os.path.join(args.data_root, "val")

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tf)

    num_classes = len(train_ds.classes)
    print("Classes:", train_ds.classes)
    print("Num classes:", num_classes)
    print("Train size:", len(train_ds), "Val size:", len(val_ds))

    # Print class distribution and compute class weights
    train_targets = [y for _, y in train_ds.samples]
    class_counts = torch.bincount(torch.tensor(train_targets), minlength=num_classes)
    for i, name in enumerate(train_ds.classes):
        print(f"  {name}: {class_counts[i].item()} train samples")

    # Inverse-frequency class weights: (N_total / (K * N_class))^power
    if args.class_weights:
        cw = len(train_targets) / (num_classes * class_counts.float())
        if args.class_weight_power != 1.0:
            cw = cw ** args.class_weight_power
        class_weight_tensor = cw.to(device)
        print(f"  Class weights (power={args.class_weight_power}): {[f'{w:.3f}' for w in cw.tolist()]}")
    else:
        class_weight_tensor = None

    # WeightedRandomSampler: oversample minority class so batches are balanced
    train_sampler = None
    shuffle_train = True
    if getattr(args, 'balanced_sampling', False):
        from torch.utils.data import WeightedRandomSampler
        sample_weights = torch.zeros(len(train_targets))
        for i, y in enumerate(train_targets):
            sample_weights[i] = 1.0 / class_counts[y].float()
        train_sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_targets), replacement=True)
        shuffle_train = False  # sampler and shuffle are mutually exclusive
        print(f"  Balanced sampling enabled (WeightedRandomSampler)")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=shuffle_train,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    model = ResNetJEM(
        num_classes=num_classes,
        pretrained=args.pretrained,
        use_spectral_norm=args.spectral_norm,
        aux_energy_head=getattr(args, 'aux_energy_head', False),
        dropout=getattr(args, 'dropout', 0.0),
    ).to(device)

    # VOS setup
    vos = None
    if getattr(args, 'vos', False):
        vos = VirtualOutlierSynthesizer(
            feat_dim=512,  # ResNet18 penultimate layer
            num_classes=num_classes,
            queue_size=1000,
            start_epoch=args.vos_start_epoch,
        )
        print(f"  VOS enabled: lambda={args.lambda_vos}, start_epoch={args.vos_start_epoch}")

    # Differential learning rate: lower LR for pretrained backbone
    if args.pretrained and args.backbone_lr_scale < 1.0:
        backbone_params = []
        head_params = []
        for name, param in model.named_parameters():
            if "fc" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
        param_groups = [
            {"params": backbone_params, "lr": args.lr * args.backbone_lr_scale},
            {"params": head_params, "lr": args.lr},
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": args.lr}]

    if args.sam:
        optimizer = SAM(param_groups, base_optimizer_cls=torch.optim.AdamW,
                        rho=args.sam_rho, weight_decay=args.weight_decay)
        print(f"  Using SAM optimizer (rho={args.sam_rho})")
    else:
        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    # Cosine annealing with linear warmup
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.lr_warmup_epochs * len(train_loader)
    scheduler = CosineWarmupScheduler(optimizer, warmup_steps=warmup_steps,
                                       total_steps=total_steps, min_lr_ratio=args.min_lr_ratio)

    # Mixed precision
    scaler = GradScaler(enabled=args.amp)

    # Replay buffer for SGLD
    replay_buffer = ReplayBuffer(max_size=args.replay_buffer_size, device=device)

    # Clamp bounds in normalized space
    clamp_min, clamp_max = _compute_norm_bounds(mean, std)
    clamp_min = clamp_min.to(device)
    clamp_max = clamp_max.to(device)

    # EMA
    ema = None
    if args.ema_decay and args.ema_decay > 0.0:
        ema = EMA(model, decay=args.ema_decay)

    csv_path = os.path.join(out_dir, "metrics.csv")
    write_csv_header(csv_path)

    best_val_acc = -1.0
    best_val_bal_acc = -1.0
    best_epoch = 0
    bad_epochs = 0
    best_model_path = os.path.join(out_dir, "best_model.pt")

    loss_type = f"focal(gamma={args.focal_gamma})" if args.focal_loss else "CE"
    opt_type = f"SAM(rho={args.sam_rho})+AdamW" if args.sam else "AdamW"
    vos_str = f" VOS(λ={args.lambda_vos},start={args.vos_start_epoch})" if getattr(args, 'vos', False) else ""
    aux_str = " aux_energy_head=True" if getattr(args, 'aux_energy_head', False) else ""
    stain_str = " stain_norm=True" if getattr(args, 'stain_norm', False) else ""
    print(f"\nConfig: JEM={'OFF' if args.no_jem else 'ON'} ST-JEM={args.st_jem} "
          f"loss={loss_type} opt={opt_type} spectral_norm={args.spectral_norm} strong_aug={args.strong_aug} "
          f"EMA={args.ema_decay} label_smooth={args.label_smoothing} "
          f"lambda_warmup={args.lambda_warmup_epochs}ep{vos_str}{aux_str}{stain_str}\n")

    # Training loop
    for epoch in range(1, args.epochs + 1):
        # Classifier-only warmup
        jem_enabled = (not args.no_jem) and (epoch > args.warmup_epochs)

        # Lambda warmup: linearly ramp from 0 to args.lambda_px over lambda_warmup_epochs
        if jem_enabled and args.lambda_warmup_epochs > 0:
            jem_epoch = epoch - args.warmup_epochs  # how many JEM epochs so far
            ramp = min(1.0, jem_epoch / args.lambda_warmup_epochs)
            lambda_px_now = args.lambda_px * ramp
        elif jem_enabled:
            lambda_px_now = args.lambda_px
        else:
            lambda_px_now = 0.0

        # VOS: fit Gaussians and enable loss after start_epoch
        lambda_vos_now = 0.0
        if vos is not None and epoch >= args.vos_start_epoch:
            if not vos.ready:
                vos.fit()
            if vos.ready:
                lambda_vos_now = args.lambda_vos

        (
            train_loss,
            train_clf,
            train_acc,
            train_posE,
            train_negE,
            train_gen,
        ) = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            jem=jem_enabled,
            st_jem=args.st_jem,
            sgld_mult=args.sgld_mult,
            replay_buffer=replay_buffer,
            lambda_px=lambda_px_now,
            sgld_steps=args.sgld_steps,
            sgld_step_size=args.sgld_step_size,
            sgld_noise_scale=args.sgld_noise_scale,
            clamp_min=clamp_min,
            clamp_max=clamp_max,
            ema=ema,
            label_smoothing=args.label_smoothing,
            use_amp=args.amp,
            reinit_prob=args.reinit_prob,
            class_weight=class_weight_tensor,
            use_focal_loss=args.focal_loss,
            focal_gamma=args.focal_gamma,
            use_sam=args.sam,
            vos=vos,
            lambda_vos=lambda_vos_now,
            mixup_alpha=getattr(args, 'mixup_alpha', 0.0),
            logit_norm=getattr(args, 'logit_norm', False),
            logit_norm_tau=getattr(args, 'logit_norm_tau', 0.04),
        )

        # Eval with EMA weights if enabled
        if ema is not None:
            tmp = ResNetJEM(num_classes=num_classes, pretrained=False,
                           use_spectral_norm=args.spectral_norm,
                           aux_energy_head=getattr(args, 'aux_energy_head', False),
                           dropout=getattr(args, 'dropout', 0.0)).to(device)
            tmp.load_state_dict(model.state_dict(), strict=True)
            ema.copy_to(tmp)
            val_loss, val_acc, val_posE, val_bal_acc, val_macro_f1, per_class_f1 = evaluate(
                tmp, val_loader, device, num_classes
            )
        else:
            val_loss, val_acc, val_posE, val_bal_acc, val_macro_f1, per_class_f1 = evaluate(
                model, val_loader, device, num_classes
            )

        lr_now = optimizer.param_groups[-1]["lr"]  # head LR

        append_csv_row(csv_path, [
            epoch, train_loss, train_clf, train_acc, train_posE, train_negE, train_gen,
            val_loss, val_acc, val_posE, val_bal_acc, val_macro_f1, lambda_px_now, lr_now,
        ])

        print(
            f"Epoch {epoch:03d} | "
            f"train loss {train_loss:.4f} clf {train_clf:.4f} acc {train_acc:.4f} "
            f"posE {train_posE:.3f} negE {train_negE:.3f} gen {train_gen:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} bal_acc {val_bal_acc:.4f} F1 {val_macro_f1:.4f} | "
            f"lr {lr_now:.2e} lambda {lambda_px_now:.5f}"
        )

        # Best model tracking (using balanced accuracy as primary metric)
        improved = False
        if val_bal_acc > best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_val_acc = val_acc
            best_epoch = epoch
            improved = True

            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "classes": train_ds.classes,
                "args": vars(args),
                "val_acc": val_acc,
                "val_bal_acc": val_bal_acc,
                "val_macro_f1": val_macro_f1,
                "per_class_f1": per_class_f1,
            }
            if ema is not None:
                ckpt["ema"] = ema.shadow
            torch.save(ckpt, best_model_path)
            print(f"  -> New best model saved (bal_acc={val_bal_acc:.4f}, acc={val_acc:.4f})")

        # Also save periodic checkpoints every 5 epochs
        if epoch % 5 == 0:
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "classes": train_ds.classes,
                "args": vars(args),
            }
            if ema is not None:
                ckpt["ema"] = ema.shadow
            torch.save(ckpt, os.path.join(out_dir, f"ckpt_epoch_{epoch:03d}.pt"))

        # Early stopping
        if improved:
            bad_epochs = 0
        else:
            bad_epochs += 1

        if args.early_stop > 0 and bad_epochs >= args.early_stop:
            print(f"\nEarly stopping: no improvement for {args.early_stop} epochs.")
            break

    # Print final summary
    print(f"\nDone. Best epoch: {best_epoch}")
    print(f"Best val acc: {best_val_acc:.4f}, balanced acc: {best_val_bal_acc:.4f}")
    print(f"Best model: {best_model_path}")
    print(f"Logs: {csv_path}")
    print(f"Outputs: {out_dir}")

    # Auto-run full evaluation on best model
    if os.path.exists(best_model_path):
        print("\n--- Running post-training evaluation on best model ---")
        try:
            from evaluate_model import ResNetJEM as EvalModel, run_evaluation, \
                compute_binary_metrics, compute_multiclass_metrics, \
                compute_ece, compute_brier_score, \
                find_optimal_threshold, run_tta, \
                plot_confusion_matrix, plot_roc, plot_pr, plot_reliability_diagram, \
                plot_energy_histogram

            # Load best model
            best_ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
            eval_model = EvalModel(num_classes=num_classes, pretrained=False,
                                    use_spectral_norm=args.spectral_norm,
                                    aux_energy_head=getattr(args, 'aux_energy_head', False))
            if "ema" in best_ckpt:
                eval_model.load_state_dict(best_ckpt["ema"], strict=True)
            else:
                eval_model.load_state_dict(best_ckpt["model"], strict=True)
            eval_model.to(device).eval()

            eval_dir = os.path.join(out_dir, "eval_val")
            plot_dir = os.path.join(eval_dir, "plots")
            os.makedirs(plot_dir, exist_ok=True)

            all_logits, all_labels, all_preds, all_probs, all_energies = run_evaluation(
                eval_model, val_loader, device, train_ds.classes
            )

            eval_metrics = {}

            if num_classes == 2:
                pos_label = train_ds.classes.index("malignant") if "malignant" in train_ds.classes else 1
                pos_probs = all_probs[:, pos_label]
                binary_m, fpr_l, tpr_l, prec_l, rec_l = compute_binary_metrics(
                    all_labels, all_preds, pos_probs, pos_label)
                eval_metrics.update(binary_m)

                # Save ROC/PR data
                import csv as csv_mod
                with open(os.path.join(eval_dir, "roc_data.csv"), "w", newline="") as f:
                    w = csv_mod.writer(f)
                    w.writerow(["fpr", "tpr"])
                    for fp, tp in zip(fpr_l, tpr_l):
                        w.writerow([fp, tp])
                with open(os.path.join(eval_dir, "pr_data.csv"), "w", newline="") as f:
                    w = csv_mod.writer(f)
                    w.writerow(["recall", "precision"])
                    for r, p in zip(rec_l, prec_l):
                        w.writerow([r, p])

                plot_roc(fpr_l, tpr_l, eval_metrics["roc_auc"], plot_dir)
                plot_pr(prec_l, rec_l, eval_metrics["pr_auc"], plot_dir)

                # Threshold optimization
                best_thresh, thresh_m = find_optimal_threshold(
                    all_labels, pos_probs, pos_label)
                eval_metrics["optimal_threshold"] = best_thresh
                for k, v in thresh_m.items():
                    eval_metrics[f"thresh_{k}"] = v

                # TTA
                tta_logits, tta_labels, tta_preds, tta_probs, tta_energies = run_tta(
                    eval_model, val_loader, device)
                tta_pos_probs = tta_probs[:, pos_label]
                tta_m, _, _, _, _ = compute_binary_metrics(
                    tta_labels, tta_preds, tta_pos_probs, pos_label)
                for k, v in tta_m.items():
                    if isinstance(v, (int, float)):
                        eval_metrics[f"tta_{k}"] = v

                # TTA + threshold
                tta_thresh, tta_thresh_m = find_optimal_threshold(
                    tta_labels, tta_pos_probs, pos_label)
                eval_metrics["tta_optimal_threshold"] = tta_thresh
                for k, v in tta_thresh_m.items():
                    eval_metrics[f"tta_thresh_{k}"] = v

            else:
                multi_m = compute_multiclass_metrics(all_labels, all_preds, all_probs, num_classes)
                eval_metrics.update(multi_m)

            ece, bin_data = compute_ece(all_labels, all_probs, all_preds, n_bins=15)
            brier = compute_brier_score(all_labels, all_probs, num_classes)
            eval_metrics["ece"] = ece
            eval_metrics["brier_score"] = brier

            # Calibration data
            import csv as csv_mod
            with open(os.path.join(eval_dir, "calibration_data.csv"), "w", newline="") as f:
                w = csv_mod.DictWriter(f, fieldnames=["bin_lo", "bin_hi", "count",
                                       "avg_confidence", "avg_accuracy", "gap"])
                w.writeheader()
                w.writerows(bin_data)
            plot_reliability_diagram(bin_data, ece, plot_dir)

            eval_metrics["mean_energy"] = float(all_energies.mean())
            for c, cname in enumerate(train_ds.classes):
                mask = all_labels == c
                if mask.sum() > 0:
                    eval_metrics[f"mean_energy_{cname}"] = float(all_energies[mask].mean())

            # Confusion matrix
            cm = np.zeros((num_classes, num_classes), dtype=int)
            for t, p in zip(all_labels, all_preds):
                cm[t, p] += 1
            eval_metrics["confusion_matrix"] = cm.tolist()
            plot_confusion_matrix(cm, train_ds.classes, plot_dir)
            plot_energy_histogram(all_energies, all_labels, train_ds.classes, plot_dir)

            # Predictions CSV
            with open(os.path.join(eval_dir, "predictions.csv"), "w", newline="") as f:
                w = csv_mod.writer(f)
                header = ["index", "true_label", "true_class", "pred_label", "pred_class",
                          "correct", "energy"] + [f"prob_{n}" for n in train_ds.classes]
                w.writerow(header)
                for i in range(len(all_labels)):
                    row = [i, int(all_labels[i]), train_ds.classes[all_labels[i]],
                           int(all_preds[i]), train_ds.classes[all_preds[i]],
                           int(all_preds[i] == all_labels[i]), float(all_energies[i]),
                           ] + [float(all_probs[i, c]) for c in range(num_classes)]
                    w.writerow(row)

            # Save metrics JSON
            eval_metrics_json = {}
            for k, v in eval_metrics.items():
                if isinstance(v, (int, float, str, bool, list)):
                    eval_metrics_json[k] = v
                elif isinstance(v, dict):
                    eval_metrics_json[k] = {str(kk): vv for kk, vv in v.items()}
            eval_metrics_json["checkpoint"] = best_model_path
            eval_metrics_json["split"] = "val"
            eval_metrics_json["n_samples"] = len(all_labels)
            eval_metrics_json["class_names"] = train_ds.classes
            eval_metrics_json["train_args"] = vars(args)

            with open(os.path.join(eval_dir, "metrics.json"), "w") as f:
                json.dump(eval_metrics_json, f, indent=2)

            print(f"\n{'='*60}")
            print(f"FINAL EVALUATION (best model, epoch {best_epoch})")
            print(f"{'='*60}")
            for k in ["accuracy", "balanced_accuracy", "sensitivity", "specificity",
                      "precision", "recall", "f1_macro", "roc_auc", "pr_auc",
                      "ece", "brier_score", "mean_energy",
                      "optimal_threshold", "thresh_balanced_accuracy",
                      "thresh_sensitivity", "thresh_specificity",
                      "tta_accuracy", "tta_balanced_accuracy",
                      "tta_thresh_balanced_accuracy"]:
                if k in eval_metrics:
                    print(f"  {k:25s}: {eval_metrics[k]:.4f}")
            print(f"{'='*60}")
            print(f"Eval outputs: {eval_dir}/")

        except Exception as e:
            print(f"  [warn] Auto-evaluation failed: {e}")
            print(f"  Run manually: python evaluate_model.py --checkpoint {best_model_path} --data-root {args.data_root}")


if __name__ == "__main__":
    main()

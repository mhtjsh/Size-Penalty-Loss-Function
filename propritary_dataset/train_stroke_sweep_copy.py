"""
train_stroke_sweep_copy.py
======================
Sequential training of 5 SIZE_PENALTY_THRESHOLD sweep models on GPU 1 (v4).

Training order: Ts=200 → 300 → 400 → 500 → 600
After each model completes, inference is spawned on GPU 2 (fallback GPU 0).

v4 changes vs v3:
  ✓ Distance transform loss REMOVED entirely
  ✓ Mismatch channel: SAME intensity aug params for ADC & DWI, then recompute
  ✓ Elastic deformation RE-ENABLED at P=0.15
  ✓ Dropout 0.1 → 0.20, n_patches 4 → 6, small_patch_prob 0.4 → 0.2
  ✓ Val evaluation: patched with pos_ratio=0.0 (fair loss comparison)
  ✓ EMA-smoothed composite val_score for early stopping + model selection
  ✓ val_score = mean_Dice − 0.3 × missed_lesion_rate
  ✓ Epochs 300 → 400

Loss Functions (v4):
  DiceLoss        — global segmentation accuracy
  BlobLoss        — instance-aware, equal weight per connected lesion
  SizePenaltyLoss — prevents tiny-lesion collapse
  Combined: L = 1.0*Dice + 0.5*Blob + 0.2*Size

Usage:
  CUDA_VISIBLE_DEVICES=1 python3 train_stroke_sweep_copy.py
  CUDA_VISIBLE_DEVICES=1 python3 train_stroke_sweep_copy.py --sanity
  CUDA_VISIBLE_DEVICES=1 python3 train_stroke_sweep_copy.py --model_id 1
"""

# ── GPU assignment MUST be set before any CUDA call or torch import ────────
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"   # training: GPU 1 exclusively

import argparse
import sys
import time
import json
import subprocess
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.ndimage import label as scipy_label

from config_stroke_sweep_copy import get_sweep_configs, print_config, get_config_by_model_id


# ══════════════════════════════════════════════════════════════════════
# SECTION 1: DATASET
# Three-channel: ADC | DWI | Mismatch(causal)
# No distance_target — distance loss removed in v4
# ══════════════════════════════════════════════════════════════════════

class TriModalDataset(Dataset):
    """
    Loads ADC + DWI from CSV paths.
    Computes the causal mismatch channel on-the-fly AFTER augmentation.

    Channel stack order: [ADC, DWI, Mismatch]  → (3, D, H, W)

    v4 augmentation policy:
      Spatial  → applied IDENTICALLY to ADC, DWI, mask
      Intensity → SAME parameters for ADC and DWI (preserves ratio for mismatch)
      Mismatch is DERIVED from augmented+clipped ADC and DWI — never augmented directly.
    """

    def __init__(self, adc_paths, dwi_paths, mask_paths,
                 augment=False, config=None,
                 patch_size=(32, 128, 128),
                 pos_ratio=0.75,
                 n_patches=4):
        self.adc_paths  = list(adc_paths)
        self.dwi_paths  = list(dwi_paths)
        self.mask_paths = list(mask_paths)
        self.augment    = augment
        self.config     = config
        self.patch_size = patch_size
        self.pos_ratio  = pos_ratio
        self.n_patches  = n_patches

    def __len__(self):
        return len(self.adc_paths) * self.n_patches

    def _normalize_to_unit(self, vol, lo_pct=1, hi_pct=99):
        """Percentile clip then scale to [0, 1]."""
        lo = np.percentile(vol, lo_pct)
        hi = np.percentile(vol, hi_pct)
        vol = np.clip(vol, lo, hi)
        return (vol - lo) / (hi - lo + 1e-8)

    def __getitem__(self, idx):
        vol_idx = idx % len(self.adc_paths)

        # ── STEP 1: Load raw arrays ──────────────────────────────────────
        adc  = np.load(self.adc_paths [vol_idx]).astype(np.float32)
        dwi  = np.load(self.dwi_paths [vol_idx]).astype(np.float32)
        mask = np.load(self.mask_paths[vol_idx]).astype(np.float32)
        mask = (mask > 0).astype(np.float32)   # binarise

        # ── STEP 2: Percentile normalise BOTH channels to [0, 1] ────────
        lo_p = self.config.NORM_LO_PCT if self.config else 1
        hi_p = self.config.NORM_HI_PCT if self.config else 99
        adc  = self._normalize_to_unit(adc, lo_p, hi_p)
        dwi  = self._normalize_to_unit(dwi, lo_p, hi_p)

        # ── STEP 3: Spatial + intensity augmentation (training only) ─────
        if self.augment:
            adc, dwi, mask = self._augment(adc, dwi, mask)

        # ── STEP 4: Extract patch (same crop for all arrays) ─────────────
        adc_p, dwi_p, msk_p = self._extract_patch(adc, dwi, mask)

        # ── STEP 5: Compute CAUSAL STROKE SIGNATURE (mismatch) ──────────
        # Computed from augmented, patched, CLIPPED ADC and DWI.
        adc_p = np.clip(adc_p, 0.0, 1.0)
        dwi_p = np.clip(dwi_p, 0.0, 1.0)
        mismatch_p = dwi_p * (1.0 - adc_p)
        mismatch_p = np.clip(mismatch_p, 0.0, 1.0).astype(np.float32)

        # ── STEP 6: Stack → (3, D, H, W): [ADC | DWI | Mismatch] ────────
        image = np.stack([adc_p, dwi_p, mismatch_p], axis=0).copy()

        return {
            "image": torch.from_numpy(image),                     # (3, D, H, W)
            "label": torch.from_numpy(msk_p[np.newaxis].copy()),  # (1, D, H, W)
        }

    # ──────────────────────────────────────────────────────────────────
    # Patch extraction
    # ──────────────────────────────────────────────────────────────────

    def _extract_patch(self, adc, dwi, mask):
        D, H, W    = adc.shape
        pd, ph, pw = self.patch_size
        pd = min(pd, D); ph = min(ph, H); pw = min(pw, W)

        lesion_voxels = np.argwhere(mask > 0)
        use_positive  = (np.random.random() < self.pos_ratio
                         and len(lesion_voxels) > 0)

        if use_positive:
            c  = lesion_voxels[np.random.randint(len(lesion_voxels))]
            cd = int(c[0]) + np.random.randint(-pd // 2, pd // 2 + 1)
            ch = int(c[1]) + np.random.randint(-ph // 3, ph // 3 + 1)
            cw = int(c[2]) + np.random.randint(-pw // 3, pw // 3 + 1)
            sd = int(np.clip(cd - pd // 2, 0, D - pd))
            sh = int(np.clip(ch - ph // 2, 0, H - ph))
            sw = int(np.clip(cw - pw // 2, 0, W - pw))
        else:
            sd = np.random.randint(0, max(1, D - pd + 1))
            sh = np.random.randint(0, max(1, H - ph + 1))
            sw = np.random.randint(0, max(1, W - pw + 1))

        s = np.s_[sd:sd+pd, sh:sh+ph, sw:sw+pw]
        return adc[s], dwi[s], mask[s]

    # ──────────────────────────────────────────────────────────────────
    # Augmentation — v4: SAME intensity params for ADC & DWI
    # ──────────────────────────────────────────────────────────────────

    def _augment(self, adc, dwi, mask):
        """
        Spatial augmentations: applied IDENTICALLY to adc, dwi, mask.
        Intensity augmentations: SAME random parameters applied to BOTH adc and dwi.
        Mismatch is derived from augmented adc/dwi in __getitem__ — never augmented here.
        """
        cfg = self.config

        def p(attr, default):
            return getattr(cfg, attr, default) if cfg else default

        # ── Spatial: axis flips ────────────────────────────────────────
        if np.random.random() < p("AUG_FLIP_PROB", 0.5):   # W flip
            adc  = np.flip(adc,  axis=2).copy()
            dwi  = np.flip(dwi,  axis=2).copy()
            mask = np.flip(mask, axis=2).copy()
        if np.random.random() < p("AUG_FLIP_PROB", 0.5):   # H flip
            adc  = np.flip(adc,  axis=1).copy()
            dwi  = np.flip(dwi,  axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
        if np.random.random() < 0.3:                         # D flip (conservative)
            adc  = np.flip(adc,  axis=0).copy()
            dwi  = np.flip(dwi,  axis=0).copy()
            mask = np.flip(mask, axis=0).copy()

        # ── Spatial: elastic deformation (v4: re-enabled) ─────────────
        if np.random.random() < p("AUG_ELASTIC_PROB", 0.15):
            adc, dwi, mask = self._elastic_deform_2d(adc, dwi, mask)

        # ── Spatial: cutout (only on background regions) ──────────────
        if np.random.random() < p("AUG_CUTOUT_PROB", 0.2):
            adc, dwi = self._cutout_dual(adc, dwi, mask)

        # ── Intensity: SAME parameters for ADC and DWI (v4 fix) ──────
        # This preserves the ratio relationship needed for mismatch computation
        if np.random.random() < p("AUG_INTENSITY_PROB", 0.4):
            scale = np.random.uniform(0.90, 1.10)
            shift = np.random.uniform(-0.08, 0.08)
            adc = adc * scale + shift
            dwi = dwi * scale + shift
        if np.random.random() < p("AUG_NOISE_PROB", 0.4):
            noise_std = np.random.uniform(0.01, 0.05)
            adc = adc + np.random.normal(0, noise_std, adc.shape).astype(np.float32)
            dwi = dwi + np.random.normal(0, noise_std, dwi.shape).astype(np.float32)
        if np.random.random() < p("AUG_GAMMA_PROB", 0.3):
            gamma = np.random.uniform(0.7, 1.5)
            adc = _apply_gamma(adc, gamma)
            dwi = _apply_gamma(dwi, gamma)

        # Clip to [0,1] after intensity augmentation — mismatch computed later from clipped
        adc  = np.clip(adc,  0.0, 1.0)
        dwi  = np.clip(dwi,  0.0, 1.0)
        return adc, dwi, mask

    def _elastic_deform_2d(self, adc, dwi, mask, alpha=15, sigma=3):
        """Elastic deformation in-plane (H×W), per slice, applied identically."""
        D, H, W = adc.shape
        dx = gaussian_filter(np.random.randn(H, W).astype(np.float32), sigma) * alpha
        dy = gaussian_filter(np.random.randn(H, W).astype(np.float32), sigma) * alpha
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        cy = np.clip(yy + dy, 0, H - 1)
        cx = np.clip(xx + dx, 0, W - 1)
        new_adc = np.zeros_like(adc); new_dwi = np.zeros_like(dwi)
        new_msk = np.zeros_like(mask)
        for d in range(D):
            new_adc[d] = map_coordinates(adc[d],  [cy, cx], order=1, mode="reflect")
            new_dwi[d] = map_coordinates(dwi[d],  [cy, cx], order=1, mode="reflect")
            new_msk[d] = map_coordinates(mask[d], [cy, cx], order=0, mode="reflect")
        return new_adc, new_dwi, new_msk

    def _cutout_dual(self, adc, dwi, mask, max_holes=3, max_size=32):
        """Zero out small background cuboids in ADC and DWI (not mask)."""
        D, H, W = adc.shape
        for _ in range(np.random.randint(1, max_holes + 1)):
            h = np.random.randint(8, max_size)
            w = np.random.randint(8, max_size)
            d = np.random.randint(2, min(8, D))
            y = np.random.randint(0, max(1, H - h))
            x = np.random.randint(0, max(1, W - w))
            z = np.random.randint(0, max(1, D - d))
            if mask[z:z+d, y:y+h, x:x+w].sum() == 0:
                adc[z:z+d, y:y+h, x:x+w] = 0.0
                dwi[z:z+d, y:y+h, x:x+w] = 0.0
        return adc, dwi


def _apply_gamma(img, gamma):
    img_min   = img.min()
    img_range = img.max() - img_min + 1e-8
    img_01    = np.clip((img - img_min) / img_range, 0.0, 1.0)
    return np.power(img_01, gamma) * img_range + img_min


# ══════════════════════════════════════════════════════════════════════
# SECTION 2: SIZE-STRATIFIED WEIGHTED SAMPLER
# ══════════════════════════════════════════════════════════════════════

def build_size_stratified_sampler(mask_paths, config, n_patches):
    """Assign per-volume weights based on lesion voxel count."""
    w_tiny  = getattr(config, "LESION_WEIGHT_TINY",  5.0)
    w_small = getattr(config, "LESION_WEIGHT_SMALL", 3.0)
    w_large = getattr(config, "LESION_WEIGHT_LARGE", 2.0)

    base_weights = []
    for mp in mask_paths:
        m    = np.load(mp).astype(np.float32)
        nvox = int((m > 0).sum())
        if   nvox == 0:      w = 1.0
        elif nvox < 500:     w = w_tiny
        elif nvox < 5000:    w = w_small
        else:                w = w_large
        base_weights.append(w)

    weights_exp = base_weights * n_patches
    return WeightedRandomSampler(
        torch.tensor(weights_exp, dtype=torch.float),
        num_samples=len(weights_exp),
        replacement=True,
    )


# ══════════════════════════════════════════════════════════════════════
# SECTION 3: MODEL — AttentionUNet3D (3 channels, NO deep supervision)
# ══════════════════════════════════════════════════════════════════════

class ResConvBlock3D(nn.Module):
    """Residual conv block: 2× [Conv → InstanceNorm → LeakyReLU] + skip proj."""
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout3d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.proj = (nn.Conv3d(in_ch, out_ch, 1, bias=False)
                     if in_ch != out_ch else nn.Identity())

    def forward(self, x):
        return self.conv(x) + self.proj(x)


class ASPP3D(nn.Module):
    """Atrous Spatial Pyramid Pooling bottleneck."""
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        mid = max(out_ch // 4, 1)
        self.b1 = nn.Sequential(
            nn.Conv3d(in_ch, mid, 1, bias=False),
            nn.InstanceNorm3d(mid, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.b2 = nn.Sequential(
            nn.Conv3d(in_ch, mid, 3, padding=2, dilation=2, bias=False),
            nn.InstanceNorm3d(mid, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.b3 = nn.Sequential(
            nn.Conv3d(in_ch, mid, 3, padding=4, dilation=4, bias=False),
            nn.InstanceNorm3d(mid, affine=True), nn.LeakyReLU(0.01, inplace=True))
        self.b_gap = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_ch, mid, 1, bias=False),
            nn.LeakyReLU(0.01, inplace=True))
        self.fuse = nn.Sequential(
            nn.Conv3d(mid * 4, out_ch, 1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout3d(dropout) if dropout > 0 else nn.Identity())

    def forward(self, x):
        gap = F.interpolate(self.b_gap(x), size=x.shape[2:],
                            mode="trilinear", align_corners=False)
        return self.fuse(torch.cat([self.b1(x), self.b2(x), self.b3(x), gap], dim=1))


class AttentionGate3D(nn.Module):
    """Soft attention gate — focuses decoder on relevant spatial regions."""
    def __init__(self, gate_ch, skip_ch, inter_ch):
        super().__init__()
        self.Wg   = nn.Sequential(nn.Conv3d(gate_ch, inter_ch, 1, bias=False),
                                   nn.InstanceNorm3d(inter_ch, affine=True))
        self.Ws   = nn.Sequential(nn.Conv3d(skip_ch, inter_ch, 1, bias=False),
                                   nn.InstanceNorm3d(inter_ch, affine=True))
        self.psi  = nn.Sequential(nn.Conv3d(inter_ch, 1, 1, bias=False), nn.Sigmoid())
        self.relu = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, gate, skip):
        g = self.Wg(gate)
        s = self.Ws(skip)
        if g.shape[2:] != s.shape[2:]:
            g = F.interpolate(g, size=s.shape[2:], mode="trilinear", align_corners=False)
        return skip * self.psi(self.relu(g + s))


class AttentionUNet3D(nn.Module):
    """
    3D Attention U-Net with ASPP bottleneck.
    in_channels = 3  (ADC | DWI | Mismatch)
    forward() returns (logits, sigmoid_output) — no deep supervision.
    """
    def __init__(self, in_channels=3, num_classes=1,
                 base_filters=16, dropout=0.20):
        super().__init__()
        f = base_filters

        # ── Encoder ──────────────────────────────────────────────────
        self.enc1       = ResConvBlock3D(in_channels, f)
        self.enc2       = ResConvBlock3D(f,    f*2,  dropout=dropout)
        self.enc3       = ResConvBlock3D(f*2,  f*4,  dropout=dropout)
        self.enc4       = ResConvBlock3D(f*4,  f*8,  dropout=dropout)
        self.bottleneck = ASPP3D(f*8, f*16,          dropout=dropout * 2)

        # ── Attention gates ────────────────────────────────────────────
        self.attn4 = AttentionGate3D(f*16, f*8, f*8)
        self.attn3 = AttentionGate3D(f*8,  f*4, f*4)
        self.attn2 = AttentionGate3D(f*4,  f*2, f*2)
        self.attn1 = AttentionGate3D(f*2,  f,   f)

        # ── Decoder ───────────────────────────────────────────────────
        self.up4  = nn.ConvTranspose3d(f*16, f*8, 2, stride=2)
        self.dec4 = ResConvBlock3D(f*16, f*8,  dropout=dropout)
        self.up3  = nn.ConvTranspose3d(f*8,  f*4, 2, stride=2)
        self.dec3 = ResConvBlock3D(f*8,  f*4,  dropout=dropout)
        self.up2  = nn.ConvTranspose3d(f*4,  f*2, 2, stride=2)
        self.dec2 = ResConvBlock3D(f*4,  f*2,  dropout=dropout)
        self.up1  = nn.ConvTranspose3d(f*2,  f,   2, stride=2)
        self.dec1 = ResConvBlock3D(f*2,  f)

        # ── Final 1×1 conv → logits ───────────────────────────────────
        self.final = nn.Conv3d(f, num_classes, 1)
        self.pool = nn.MaxPool3d(2)

    def _up_attn_cat(self, up_layer, dec_layer, attn_gate, x, skip):
        d = up_layer(x)
        if d.shape[2:] != skip.shape[2:]:
            d = F.interpolate(d, size=skip.shape[2:],
                              mode="trilinear", align_corners=False)
        return dec_layer(torch.cat([d, attn_gate(x, skip)], dim=1))

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))

        d4 = self._up_attn_cat(self.up4, self.dec4, self.attn4, b,  e4)
        d3 = self._up_attn_cat(self.up3, self.dec3, self.attn3, d4, e3)
        d2 = self._up_attn_cat(self.up2, self.dec2, self.attn2, d3, e2)
        d1 = self._up_attn_cat(self.up1, self.dec1, self.attn1, d2, e1)

        logits = self.final(d1)
        output = torch.sigmoid(logits)
        return logits, output


def build_model(config):
    model = AttentionUNet3D(
        in_channels=config.IMAGE_CHANNEL,
        num_classes=config.NUM_CLASSES,
        base_filters=config.BASE_FILTERS,
        dropout=config.DROPOUT,
    )
    n = sum(p.numel() for p in model.parameters())
    print(f"  Model : AttentionUNet3D  "
          f"in_ch={config.IMAGE_CHANNEL}  "
          f"filters={config.BASE_FILTERS}  "
          f"dropout={config.DROPOUT}  "
          f"deep_sup=OFF  "
          f"params={n/1e6:.2f}M")
    return model


# ══════════════════════════════════════════════════════════════════════
# SECTION 4: LOSS FUNCTIONS (v4: Dice + Blob + Size, NO distance)
# ══════════════════════════════════════════════════════════════════════

class DiceLoss(nn.Module):
    """Global Dice loss. sigmoid applied internally."""
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred_logits, binary_mask):
        p     = torch.sigmoid(pred_logits)
        inter = (p * binary_mask).sum(dim=(2, 3, 4))
        union = p.sum(dim=(2, 3, 4)) + binary_mask.sum(dim=(2, 3, 4))
        dice  = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """
    Binary Focal Loss for segmentation.
    gamma=2.0 is the standard; higher gamma = more focus on hard voxels.
    alpha=0.25 down-weights the dominant background class.
    """
    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred_logits, binary_mask):
        # pred_logits: (B, 1, D, H, W), binary_mask: same
        p   = torch.sigmoid(pred_logits)
        # Clamp for numerical stability
        p   = torch.clamp(p, 1e-6, 1.0 - 1e-6)

        # Per-voxel focal weights
        pt      = torch.where(binary_mask == 1, p, 1.0 - p)
        alpha_t = torch.where(binary_mask == 1,
                              torch.full_like(p, self.alpha),
                              torch.full_like(p, 1.0 - self.alpha))
        focal_w = alpha_t * (1.0 - pt) ** self.gamma

        # Binary cross-entropy, then apply focal weight
        bce = F.binary_cross_entropy_with_logits(
            pred_logits, binary_mask, reduction="none"
        )
        loss = (focal_w * bce).mean()
        return loss


class FocalDiceLoss(nn.Module):
    """
    Hybrid: L = focal_weight * Focal + (1 - focal_weight) * Dice
    focal_weight=0.5 is a balanced starting point.
    """
    def __init__(self, focal_weight=0.5, gamma=2.0, alpha=0.25, smooth=1e-5):
        super().__init__()
        self.focal_weight = focal_weight
        self.focal = FocalLoss(gamma=gamma, alpha=alpha)
        self.dice  = DiceLoss(smooth=smooth)   # your existing DiceLoss, keep it

    def forward(self, pred_logits, binary_mask):
        l_focal = self.focal(pred_logits, binary_mask)
        l_dice  = self.dice(pred_logits,  binary_mask)
        return self.focal_weight * l_focal + (1.0 - self.focal_weight) * l_dice

def _get_6conn_structure():
    """6-connectivity structure for scipy_label."""
    s = np.zeros((3, 3, 3), dtype=np.int32)
    for ax, idx in [(0, (0,1,1)), (0, (2,1,1)),
                    (1, (1,0,1)), (1, (1,2,1)),
                    (2, (1,1,0)), (2, (1,1,2))]:
        s[idx] = 1
    s[1, 1, 1] = 1
    return s

_6CONN = _get_6conn_structure()


def get_instance_labels(binary_mask_np):
    """6-connectivity connected components on (D, H, W) uint8 numpy array."""
    labelled, n = scipy_label(binary_mask_np, structure=_6CONN)
    return labelled, n


class BlobLoss(nn.Module):
    """Instance-aware Dice loss — equal weight per connected lesion."""
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred_logits, binary_mask):
        pred = torch.sigmoid(pred_logits)
        B    = pred.shape[0]
        batch_losses = []

        for b in range(B):
            pred_vol = pred[b]
            mask_vol = binary_mask[b]

            mask_np   = mask_vol[0].detach().cpu().numpy().astype(np.uint8)
            labelled_np, N = get_instance_labels(mask_np)

            if N == 0:
                batch_losses.append(pred_vol.mean())
                continue

            labelled_t = (torch.from_numpy(labelled_np)
                          .to(pred_vol.device).long().unsqueeze(0))

            instance_losses = []
            for n in range(1, N + 1):
                is_this_lesion  = (labelled_t == n)
                is_other_lesion = (mask_vol > 0) & ~is_this_lesion
                domain          = ~is_other_lesion

                p_masked = pred_vol * domain.float()
                t_inst   = is_this_lesion.float()

                inter   = (p_masked * t_inst).sum()
                union   = p_masked.sum() + t_inst.sum()
                dice_n  = (2.0 * inter + self.smooth) / (union + self.smooth)
                instance_losses.append(1.0 - dice_n)

            batch_losses.append(torch.stack(instance_losses).mean())

        return torch.stack(batch_losses).mean()


class SizePenaltyLoss(nn.Module):
    """Tiny-lesion collapse prevention. Fires only when GT voxels < T_s."""
    def __init__(self, size_threshold_voxels, smooth=1e-5):
        super().__init__()
        self.T_s    = size_threshold_voxels
        self.smooth = smooth

    def forward(self, pred_logits, binary_mask):
        p   = torch.sigmoid(pred_logits)
        eps = self.smooth

        V_g = binary_mask.sum(dim=(1, 2, 3, 4))
        V_p = p.sum(dim=(1, 2, 3, 4))

        small = (V_g > 0) & (V_g < self.T_s)
        if not small.any():
            return torch.zeros(1, device=pred_logits.device).squeeze()

        V_g_s     = V_g[small]
        V_p_s     = V_p[small]
        recall    = torch.clamp(V_p_s / (V_g_s + eps), 0.0, 1.0)
        precision = torch.clamp(V_g_s / (V_p_s + eps), 0.0, 1.0)
        f1        = (2.0 * recall * precision) / (recall + precision + eps)
        return (1.0 - f1).mean()


class StrokeLoss(nn.Module):
    """
    Combined loss (v4): L = 1.0*Dice + 0.5*Blob + 0.2*Size
    No distance loss.
    """
    def __init__(self, dice_w, blob_w, size_w, size_thresh,
                 dice_smooth=1e-5, blob_smooth=1e-5):
        super().__init__()
        self.dice_w    = dice_w
        self.blob_w    = blob_w
        self.size_w    = size_w
        self.dice_loss = FocalDiceLoss(
            focal_weight=0.4,  
            gamma=2.0,          
            alpha=0.75,         
            smooth=dice_smooth
        )
        self.blob_loss = BlobLoss(smooth=blob_smooth)
        self.size_loss = SizePenaltyLoss(size_threshold_voxels=size_thresh,
                                          smooth=dice_smooth)
        self.last_components: dict = {}

    def forward(self, pred_logits, binary_mask):
        L_dice = self.dice_loss(pred_logits, binary_mask)
        L_blob = self.blob_loss(pred_logits, binary_mask)
        L_size = self.size_loss(pred_logits, binary_mask)

        total = (self.dice_w * L_dice
               + self.blob_w * L_blob
               + self.size_w * L_size)

        self.last_components = {
            "dice":     L_dice.item(),
            "blob":     L_blob.item(),
            "size":     L_size.item(),
            "total":    total.item(),
        }
        return total


# ══════════════════════════════════════════════════════════════════════
# SECTION 5: METRICS, EARLY STOPPING, SLIDING WINDOW, MISSED LESION RATE
# ══════════════════════════════════════════════════════════════════════

def dice_score(pred_sigmoid, target, threshold=0.5, smooth=1e-5):
    """Batch dice score (metric, not loss). Uses thresholded prediction."""
    pred_bin = (pred_sigmoid > threshold).float()
    inter    = (pred_bin * target).sum()
    union    = pred_bin.sum() + target.sum()
    return (2.0 * inter + smooth) / (union + smooth)


def compute_missed_lesion_rate(pred_binary_np, gt_binary_np,
                                overlap_threshold=0.1, min_gt_cc_size=10):
    """
    Compute missed lesion rate for composite val score.
    A GT lesion is "detected" if >= overlap_threshold fraction of its voxels
    are covered by prediction. GT CCs < min_gt_cc_size are skipped.

    Returns: (missed_rate, n_missed, n_total)
    """
    gt_labeled, n_gt = scipy_label(gt_binary_np.astype(np.uint8), structure=_6CONN)

    if n_gt == 0:
        return 0.0, 0, 0

    missed = 0
    counted = 0
    for cc_idx in range(1, n_gt + 1):
        gt_cc_mask = (gt_labeled == cc_idx)
        gt_cc_size = gt_cc_mask.sum()

        # Skip tiny GT components (likely annotation noise)
        if gt_cc_size < min_gt_cc_size:
            continue

        counted += 1
        overlap = pred_binary_np[gt_cc_mask].sum() / gt_cc_size

        if overlap < overlap_threshold:
            missed += 1

    if counted == 0:
        return 0.0, 0, 0

    return missed / counted, missed, counted


class EarlyStopping:
    """
    Stops training when EMA-smoothed val score stops improving.
    val_score = mean_Dice - 0.3 * missed_lesion_rate
    Uses EMA smoothing to handle noisy val metrics from small val set.
    """
    def __init__(self, patience=50, min_delta=0.0003):
        self.patience   = patience
        self.min_delta  = min_delta
        self.counter    = 0
        self.best_score = None
        self.best_epoch = 0

    def __call__(self, score, epoch):
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.best_epoch = epoch
            self.counter    = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def _gauss_weight(size, sigma=0.4):
    """Gaussian window for weighted sliding window aggregation."""
    axes  = [np.linspace(-1, 1, s) for s in size]
    grids = np.meshgrid(*axes, indexing="ij")
    w     = np.exp(-0.5 * sum(g**2 for g in grids) / sigma**2)
    return np.clip(w, w.max() * 0.01, None).astype(np.float32)


def sliding_window_inference(model, image_tensor, patch_size,
                              overlap=0.5, device="cuda", use_amp=True):
    """Weighted sliding window inference. Returns (1, 1, D, H, W) prob map."""
    model.eval()
    _, _, D, H, W = image_tensor.shape
    pd, ph, pw    = patch_size

    stride_d = max(1, int(pd * (1 - overlap)))
    stride_h = max(1, int(ph * (1 - overlap)))
    stride_w = max(1, int(pw * (1 - overlap)))

    weight    = torch.from_numpy(_gauss_weight((pd, ph, pw))).to(device)
    weight    = weight.unsqueeze(0).unsqueeze(0)
    pred_acc  = torch.zeros(1, 1, D, H, W, device=device)
    count_acc = torch.zeros(1, 1, D, H, W, device=device)

    def starts(total, patch, stride):
        s = list(range(0, total - patch + 1, stride))
        if not s or s[-1] + patch < total:
            s.append(max(0, total - patch))
        return s

    with torch.no_grad():
        for sd in starts(D, pd, stride_d):
            for sh in starts(H, ph, stride_h):
                for sw in starts(W, pw, stride_w):
                    patch = image_tensor[:, :, sd:sd+pd, sh:sh+ph, sw:sw+pw]
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        _, p = model(patch)
                    pred_acc [:, :, sd:sd+pd, sh:sh+ph, sw:sw+pw] += p * weight
                    count_acc[:, :, sd:sd+pd, sh:sh+ph, sw:sw+pw] += weight

    return pred_acc / (count_acc + 1e-8)


def sliding_window_tta(model, image_tensor, patch_size,
                       overlap=0.5, device="cuda", use_amp=True):
    """8-flip test-time augmentation using sliding window."""
    axes_list = [[], [2], [3], [4], [2,3], [2,4], [3,4], [2,3,4]]
    pred_sum  = None
    for axes in axes_list:
        x_f = image_tensor.clone()
        for ax in axes:
            x_f = torch.flip(x_f, dims=[ax])
        pred = sliding_window_inference(model, x_f, patch_size,
                                         overlap=overlap, device=device,
                                         use_amp=use_amp)
        for ax in axes:
            pred = torch.flip(pred, dims=[ax])
        pred_sum = pred if pred_sum is None else pred_sum + pred
    return pred_sum / len(axes_list)


def remove_small_components(pred_np, min_size=10):
    """Remove connected components smaller than min_size voxels."""
    if pred_np.sum() == 0:
        return pred_np
    labelled, n = scipy_label(pred_np)
    out = np.zeros_like(pred_np)
    for cid in range(1, n + 1):
        if (labelled == cid).sum() >= min_size:
            out[labelled == cid] = 1
    return out


# ══════════════════════════════════════════════════════════════════════
# SECTION 6: DATA LOADER BUILDERS
# ══════════════════════════════════════════════════════════════════════

def _make_loader(adc_paths, dwi_paths, mask_paths,
                 config, augment, patch_size, pos_ratio, n_patches,
                 batch_size=None, shuffle=True, use_sampler=False):
    """Build one DataLoader with specified patch size / pos_ratio."""
    dataset = TriModalDataset(
        adc_paths, dwi_paths, mask_paths,
        augment=augment, config=config,
        patch_size=patch_size,
        pos_ratio=pos_ratio,
        n_patches=n_patches,
    )
    sampler = None
    bs      = batch_size or config.BATCH_SIZE

    if augment and use_sampler and config.USE_WEIGHTED_SAMPLER:
        sampler = build_size_stratified_sampler(mask_paths, config, n_patches)
        shuffle = False

    nw = 0 if sys.platform == "win32" else config.NUM_WORKERS
    return DataLoader(
        dataset,
        batch_size=bs,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=nw,
        pin_memory=True,
        drop_last=augment,
        persistent_workers=(nw > 0),
    )


def make_train_loaders(adcs, dwis, masks, config):
    """Returns (large_loader, small_loader)."""
    large = _make_loader(adcs, dwis, masks, config,
                         augment=True,
                         patch_size=config.PATCH_SIZE,
                         pos_ratio=config.POS_RATIO,
                         n_patches=config.N_PATCHES,
                         use_sampler=True)
    small = None
    if config.MULTI_RES_SMALL_PROB > 0:
        small = _make_loader(adcs, dwis, masks, config,
                             augment=True,
                             patch_size=config.PATCH_SIZE_SMALL,
                             pos_ratio=1.0,
                             n_patches=config.N_PATCHES,
                             use_sampler=True)
    return large, small


def make_val_patch_loader(adcs, dwis, masks, config):
    """Val patched loader: pos_ratio=0.0 (fully random), no augmentation."""
    return _make_loader(adcs, dwis, masks, config,
                        augment=False,
                        patch_size=config.PATCH_SIZE,
                        pos_ratio=config.VAL_POS_RATIO,
                        n_patches=config.VAL_N_PATCHES,
                        batch_size=config.BATCH_SIZE,
                        shuffle=False,
                        use_sampler=False)


def make_eval_loader(adcs, dwis, masks, config):
    """Full-volume eval loader (batch_size=1, no augmentation, no patch crop)."""
    return _make_loader(adcs, dwis, masks, config,
                        augment=False,
                        patch_size=(config.IMAGE_DEPTH,
                                    config.IMAGE_HEIGHT,
                                    config.IMAGE_WIDTH),
                        pos_ratio=0.0,
                        n_patches=1,
                        batch_size=1,
                        shuffle=False,
                        use_sampler=False)


# ══════════════════════════════════════════════════════════════════════
# SECTION 7: TRAINER
# ══════════════════════════════════════════════════════════════════════

class Trainer:
    """
    Encapsulates one model's full training run (v4).
    Uses EMA-smoothed composite val_score for model selection and early stopping.
    """

    def __init__(self, config):
        self.config = config
        self.device = self._setup_device()
        self.model  = build_model(config).to(self.device)

        self.loss_fn = StrokeLoss(
            dice_w=config.DICE_WEIGHT,
            blob_w=config.BLOB_WEIGHT,
            size_w=config.SIZE_WEIGHT,
            size_thresh=config.SIZE_THRESHOLD,
            dice_smooth=config.DICE_SMOOTH,
            blob_smooth=config.BLOB_SMOOTH,
        )
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )
        self.scaler    = torch.amp.GradScaler("cuda", enabled=config.USE_AMP)
        self.scheduler = None
        self.es        = (EarlyStopping(config.EARLY_STOPPING_PATIENCE,
                                         config.EARLY_STOPPING_MIN_DELTA)
                          if config.EARLY_STOPPING else None)
        self.writer    = None
        self.ema_val_score = None   # EMA-smoothed composite val score

    def _setup_device(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
            torch.backends.cudnn.benchmark = True
            props = torch.cuda.get_device_properties(0)
            print(f"\n  GPU : {props.name}  ({props.total_memory/1e9:.1f} GB)")
        else:
            device = torch.device("cpu")
            print("\n  ⚠️  No GPU available")
        return device

    # ─────────────────────────────────────────────────────────────────
    # Train epoch
    # ─────────────────────────────────────────────────────────────────

    def _train_epoch(self, large_loader, small_loader):
        self.model.train()
        total_losses, dice_m = [], []
        comp_log = {"dice": [], "blob": [], "size": []}

        small_prob = getattr(self.config, "MULTI_RES_SMALL_PROB", 0.0)
        large_iter = iter(large_loader)
        small_iter = iter(small_loader) if small_loader else None
        n_steps    = len(large_loader)

        pbar = tqdm(range(n_steps), desc="  Train", leave=False, ncols=110)
        for _ in pbar:
            use_small = (small_iter is not None
                         and np.random.random() < small_prob)
            try:
                batch = next(small_iter) if use_small else next(large_iter)
            except StopIteration:
                if use_small:
                    small_iter = iter(small_loader)
                    batch      = next(large_iter)
                else:
                    break

            x    = batch["image"].to(self.device)
            y    = batch["label"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.config.USE_AMP):
                logits, pred = self.model(x)
                loss         = self.loss_fn(logits, y)

            if not torch.isfinite(loss) or loss.item() > 1e4:
                print(f"\n  ⚠️  Skipping batch — loss={loss.item():.2f}  "
                      f"res={'small' if use_small else 'large'}")
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.GRADIENT_CLIP)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.scheduler and self.config.LR_SCHEDULER == "onecycle":
                self.scheduler.step()

            with torch.no_grad():
                d = dice_score(pred, y)
            total_losses.append(loss.item())
            dice_m.append(d.item())
            for k in comp_log:
                comp_log[k].append(self.loss_fn.last_components.get(k, 0.0))

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                dice=f"{d.item():.4f}",
                res="S" if use_small else "L",
            )

        comp_means = {k: float(np.mean(v)) if v else 0.0 for k, v in comp_log.items()}
        print(f"\n    Components — "
              f"dice:{comp_means['dice']:.4f}  "
              f"blob:{comp_means['blob']:.4f}  "
              f"size:{comp_means['size']:.4f}")

        return (float(np.mean(total_losses)) if total_losses else 0.0,
                float(np.mean(dice_m))       if dice_m       else 0.0,
                comp_means)

    # ─────────────────────────────────────────────────────────────────
    # Val epoch — patched for loss, full-volume for Dice + missed rate
    # ─────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _val_epoch(self, patch_loader, full_loader):
        """
        Two-stage validation:
          1. Patched evaluation (pos_ratio=0.0) for comparable loss values
          2. Full-volume sliding window for Dice metric + missed lesion rate
        Returns: (val_loss, val_dice, val_missed_rate, comp_means)
        """
        self.model.eval()

        # ── Stage 1: Patched loss (fair comparison with training) ──────
        total_losses = []
        comp_log = {"dice": [], "blob": [], "size": []}

        for batch in tqdm(patch_loader, desc="  Val-L", leave=False, ncols=110):
            x = batch["image"].to(self.device)
            y = batch["label"].to(self.device)

            with torch.amp.autocast("cuda", enabled=self.config.USE_AMP):
                logits, pred = self.model(x)
                loss         = self.loss_fn(logits, y)

            total_losses.append(loss.item())
            for k in comp_log:
                comp_log[k].append(self.loss_fn.last_components.get(k, 0.0))

        comp_means = {k: float(np.mean(v)) if v else 0.0 for k, v in comp_log.items()}
        val_loss = float(np.mean(total_losses)) if total_losses else 0.0

        # ── Stage 2: Full-volume Dice + missed lesion rate ─────────────
        dice_scores = []
        missed_rates = []

        for batch in tqdm(full_loader, desc="  Val-D", leave=False, ncols=110):
            x = batch["image"].to(self.device)
            y = batch["label"]  # keep on CPU for numpy conversion

            with torch.amp.autocast("cuda", enabled=self.config.USE_AMP):
                logits, pred = self.model(x)

            pred_bin_np = (pred[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
            gt_bin_np   = y[0, 0].numpy().astype(np.uint8)

            # Post-process: remove small CCs
            pred_bin_np = remove_small_components(pred_bin_np,
                                                   min_size=self.config.MIN_CC_SIZE)

            # Dice
            smooth = 1e-5
            inter  = (pred_bin_np * gt_bin_np).sum()
            union  = pred_bin_np.sum() + gt_bin_np.sum()
            d      = (2.0 * inter + smooth) / (union + smooth)
            dice_scores.append(d)

            # Missed lesion rate
            mr, _, _ = compute_missed_lesion_rate(
                pred_bin_np, gt_bin_np,
                overlap_threshold=self.config.MISSED_OVERLAP_THRESHOLD,
                min_gt_cc_size=self.config.MIN_GT_CC_SIZE,
            )
            missed_rates.append(mr)

        val_dice   = float(np.mean(dice_scores))   if dice_scores   else 0.0
        val_missed = float(np.mean(missed_rates))   if missed_rates  else 0.0

        return val_loss, val_dice, val_missed, comp_means

    # ─────────────────────────────────────────────────────────────────
    # Main training entry point
    # ─────────────────────────────────────────────────────────────────

    def train(self, train_adcs, train_dwis, train_masks,
              val_adcs,   val_dwis,   val_masks):
        out_dir = Path(self.config.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)

        log_dir  = out_dir / "tensorboard"
        log_dir.mkdir(exist_ok=True)
        self.writer = SummaryWriter(str(log_dir))

        large_loader, small_loader = make_train_loaders(
            train_adcs, train_dwis, train_masks, self.config)
        val_patch_loader = make_val_patch_loader(
            val_adcs, val_dwis, val_masks, self.config)
        val_full_loader = make_eval_loader(
            val_adcs, val_dwis, val_masks, self.config)

        # OneCycleLR
        if self.config.LR_SCHEDULER == "onecycle":
            self.scheduler = optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.config.LEARNING_RATE,
                epochs=self.config.EPOCHS,
                steps_per_epoch=len(large_loader),
                pct_start=self.config.ONECYCLE_PCT_START,
                div_factor=self.config.ONECYCLE_DIV_FACTOR,
                final_div_factor=self.config.ONECYCLE_FINAL_DIV_FACTOR,
                anneal_strategy="cos",
            )

        best_score = -1.0
        history   = {k: [] for k in [
            "train_loss", "train_dice", "val_loss", "val_dice",
            "val_missed_rate", "val_score", "ema_val_score", "lr",
            "train_dice_comp", "train_blob_comp", "train_size_comp",
            "val_dice_comp",   "val_blob_comp",   "val_size_comp",
        ]}

        ema_decay = getattr(self.config, "EMA_DECAY", 0.9)
        miss_pen  = getattr(self.config, "MISSED_PENALTY_WEIGHT", 0.3)

        header = (f"{'Ep':>5} │ {'TrLoss':>8} │ {'TrDice':>7} │ "
                  f"{'VLoss':>8} │ {'VDice':>7} │ {'VMiss':>6} │ "
                  f"{'VScore':>7} │ {'EMA':>7} │ {'LR':>10} │ {'Time':>5}")
        print(f"\n{header}")
        print("─" * len(header))

        start_time = time.time()

        for epoch in range(1, self.config.EPOCHS + 1):
            t0 = time.time()
            tl, td, tc = self._train_epoch(large_loader, small_loader)
            vl, vd, vm, vc = self._val_epoch(val_patch_loader, val_full_loader)
            lr         = self.optimizer.param_groups[0]["lr"]
            et         = time.time() - t0

            # ── Composite val score ───────────────────────────────────
            val_score = vd - miss_pen * vm

            # ── EMA smoothing ─────────────────────────────────────────
            if self.ema_val_score is None:
                self.ema_val_score = val_score
            else:
                self.ema_val_score = ema_decay * self.ema_val_score + (1 - ema_decay) * val_score

            # ── Update history ────────────────────────────────────────
            history["train_loss"].append(tl); history["train_dice"].append(td)
            history["val_loss"].append(vl);   history["val_dice"].append(vd)
            history["val_missed_rate"].append(vm)
            history["val_score"].append(val_score)
            history["ema_val_score"].append(self.ema_val_score)
            history["lr"].append(lr)

            _COMP_KEY = {
                "train_dice_comp": "dice",  "val_dice_comp": "dice",
                "train_blob_comp": "blob",  "val_blob_comp": "blob",
                "train_size_comp": "size",  "val_size_comp": "size",
            }
            for comp, src in [("train_dice_comp", tc), ("train_blob_comp", tc),
                               ("train_size_comp", tc)]:
                history[comp].append(src.get(_COMP_KEY[comp], 0.0))
            for comp, src in [("val_dice_comp", vc), ("val_blob_comp", vc),
                               ("val_size_comp", vc)]:
                history[comp].append(src.get(_COMP_KEY[comp], 0.0))

            # ── TensorBoard ───────────────────────────────────────────
            self.writer.add_scalars("Loss/train_vs_val", {"train": tl, "val": vl}, epoch)
            self.writer.add_scalars("Dice/train_vs_val", {"train": td, "val": vd}, epoch)
            self.writer.add_scalar("Val/missed_rate", vm, epoch)
            self.writer.add_scalar("Val/score", val_score, epoch)
            self.writer.add_scalar("Val/ema_score", self.ema_val_score, epoch)
            self.writer.add_scalar("LR", lr, epoch)
            for k, v in tc.items():
                self.writer.add_scalar(f"Train_Components/{k}", v, epoch)
            for k, v in vc.items():
                self.writer.add_scalar(f"Val_Components/{k}",   v, epoch)

            # ── Save best checkpoint (using EMA val score) ─────────────
            is_best = self.ema_val_score > best_score
            if is_best:
                best_score = self.ema_val_score
                torch.save({
                    "epoch":            epoch,
                    "model_state_dict": self.model.state_dict(),
                    "val_dice":         vd,
                    "val_score":        val_score,
                    "ema_val_score":    self.ema_val_score,
                    "val_missed_rate":  vm,
                    "model_id":         self.config.MODEL_ID,
                    "size_threshold":   self.config.SIZE_THRESHOLD,
                    "in_channels":      self.config.IMAGE_CHANNEL,
                    "base_filters":     self.config.BASE_FILTERS,
                    "dropout":          self.config.DROPOUT,
                }, str(out_dir / "best_model.pth"))

            # ── Periodic checkpoint ────────────────────────────────────
            if (self.config.SAVE_CHECKPOINTS
                    and epoch % self.config.SAVE_EVERY == 0):
                ckpt_dir = out_dir / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)
                torch.save({
                    "epoch":            epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state":  self.optimizer.state_dict(),
                    "val_dice":         vd,
                    "ema_val_score":    self.ema_val_score,
                }, str(ckpt_dir / f"ckpt_epoch_{epoch:04d}.pth"))

            # ── Console print ──────────────────────────────────────────
            note = " ⭐" if is_best else ""
            if self.es and self.es.counter > 0:
                note += f" ⏳{self.es.counter}/{self.es.patience}"
            print(f"  {epoch:5d} │ {tl:8.4f} │ {td:7.4f} │ "
                  f"{vl:8.4f} │ {vd:7.4f} │ {vm:6.3f} │ "
                  f"{val_score:7.4f} │ {self.ema_val_score:7.4f} │ "
                  f"{lr:10.2e} │ {et:4.1f}s │{note}")

            # ── Early stopping (on EMA val score) ──────────────────────
            if self.es and self.es(self.ema_val_score, epoch):
                print(f"\n  ⚠️  Early stopping at epoch {epoch}  "
                      f"(best EMA score={self.es.best_score:.4f} @ ep {self.es.best_epoch})")
                break

        # ── Final bookkeeping ──────────────────────────────────────────
        self.writer.close()

        np.save(str(out_dir / "history.npy"), history)
        hist_df = pd.DataFrame({k: v for k, v in history.items() if v})
        hist_df.to_csv(str(out_dir / "history.csv"), index=False)

        elapsed = (time.time() - start_time) / 60
        print(f"\n  ✅ Training done  |  best EMA val score = {best_score:.4f}  |  "
              f"time = {elapsed:.1f} min")
        return history, best_score


# ══════════════════════════════════════════════════════════════════════
# SECTION 8: DATA SPLITTING + MAIN
# ══════════════════════════════════════════════════════════════════════

def split_dataset(csv_path, config, output_dir=None):
    """80/10/10 split, saved as split_info.csv if output_dir provided."""
    df  = pd.read_csv(csv_path)
    n   = len(df)
    idx = np.random.RandomState(config.SEED).permutation(n)

    n_train = int(n * config.TRAIN_RATIO)
    n_val   = int(n * config.VAL_RATIO)

    split_labels = [""] * n
    for i in idx[:n_train]:           split_labels[i] = "train"
    for i in idx[n_train:n_train+n_val]:  split_labels[i] = "val"
    for i in idx[n_train+n_val:]:     split_labels[i] = "test"

    df["split"] = split_labels
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        df.to_csv(str(Path(output_dir) / "split_info.csv"), index=False)

    subs = {}
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp].reset_index(drop=True)
        subs[sp] = (sub["adc"].tolist(), sub["dwi"].tolist(), sub["mask"].tolist())
    print(f"  Split — train:{len(subs['train'][0])}  "
          f"val:{len(subs['val'][0])}  test:{len(subs['test'][0])}")
    return subs


def spawn_inference(config, split_csv_path):
    """Launch inference subprocess on secondary GPU after training completes."""
    infer_script = str(Path(__file__).parent / "infer_stroke_sweep.py")
    gpu_id = config.INFER_GPU_ID

    # check if GPU is available
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10
        )
        available = [x.strip() for x in result.stdout.strip().split("\n")]
        if gpu_id not in available:
            gpu_id = config.INFER_GPU_FB
            print(f"  ⚠️  GPU {config.INFER_GPU_ID} not available, using fallback GPU {gpu_id}")
    except Exception:
        pass

    cmd = [
        "python3", infer_script,
        "--model_dir",      str(config.OUTPUT_DIR),
        "--split_csv",      str(split_csv_path),
        "--model_id",       str(config.MODEL_ID),
        "--size_threshold", str(config.SIZE_THRESHOLD),
        "--split",          "test",
        "--gpu_id",         str(gpu_id),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"\n  🚀 Spawning inference: Model {config.MODEL_ID}  "
          f"GPU {gpu_id}  Ts={config.SIZE_THRESHOLD}")
    print(f"     CMD: {' '.join(cmd)}")

    proc = subprocess.Popen(
        cmd, env=env,
        stdout=open(str(Path(config.OUTPUT_DIR) / "inference_stdout.log"), "w"),
        stderr=open(str(Path(config.OUTPUT_DIR) / "inference_stderr.log"), "w"),
    )
    print(f"     PID: {proc.pid}")
    return proc


def main():
    parser = argparse.ArgumentParser(description="Stroke sweep v4 training")
    parser.add_argument("--model_id", type=int, default=0,
                        help="Train specific model (1-5). 0 = all sequentially.")
    parser.add_argument("--sanity", action="store_true",
                        help="Run 2 epochs as sanity check.")
    args = parser.parse_args()

    print("\n" + "=" * 76)
    print("  STROKE LESION SEGMENTATION — SIZE PENALTY SWEEP v4")
    print("  Loss: Dice + Blob + Size (no distance)")
    print("  Composite val_score: Dice - 0.3 × missed_lesion_rate")
    print("  EMA-smoothed early stopping")
    print("=" * 76)

    configs = get_sweep_configs()
    if args.model_id > 0:
        configs = [get_config_by_model_id(args.model_id)]

    if args.sanity:
        for c in configs:
            c.EPOCHS = 2
            c.SAVE_CHECKPOINTS = False
            c.EARLY_STOPPING = False
            c.N_PATCHES = 2
            c.VAL_N_PATCHES = 2
            c.BATCH_SIZE = 4
            c.NUM_WORKERS = 4
        print("\n  🩺 SANITY MODE — 2 epochs, small batches\n")

    inference_procs = []

    for ci, config in enumerate(configs):
        print_config(config)

        # Split (same for all models via same SEED)
        subs = split_dataset(config.DATASET_CSV, config, config.OUTPUT_DIR)

        train_adcs, train_dwis, train_masks = subs["train"]
        val_adcs,   val_dwis,   val_masks   = subs["val"]
        # test_adcs, test_dwis, test_masks = subs["test"]  # used by inference

        print(f"\n  Training Model {config.MODEL_ID} ({config.MODEL_NAME})  "
              f"Ts={config.SIZE_THRESHOLD}  [{ci+1}/{len(configs)}]\n")

        trainer = Trainer(config)
        history, best_score = trainer.train(
            train_adcs, train_dwis, train_masks,
            val_adcs,   val_dwis,   val_masks)

        # Save final summary
        summary = {
            "model_id":        config.MODEL_ID,
            "model_name":      config.MODEL_NAME,
            "size_threshold":  config.SIZE_THRESHOLD,
            "best_ema_score":  best_score,
            "final_val_dice":  history["val_dice"][-1]  if history["val_dice"]  else 0,
            "final_val_missed": history["val_missed_rate"][-1] if history["val_missed_rate"] else 0,
            "total_epochs":    len(history["train_loss"]),
        }
        with open(str(Path(config.OUTPUT_DIR) / "training_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        # Spawn inference (non-blocking)
        if not args.sanity:
            split_csv = str(Path(config.OUTPUT_DIR) / "split_info.csv")
            proc = spawn_inference(config, split_csv)
            inference_procs.append(proc)

        # Clean up GPU memory
        del trainer
        torch.cuda.empty_cache()
        import gc; gc.collect()

    # Wait for inference to complete
    if inference_procs:
        print(f"\n  ⏳ Waiting for {len(inference_procs)} inference process(es)...")
        for proc in inference_procs:
            proc.wait()
            print(f"     PID {proc.pid} → exit code {proc.returncode}")

    print("\n" + "=" * 76)
    print("  ✅ ALL MODELS COMPLETE")
    print("=" * 76)


if __name__ == "__main__":
    main()
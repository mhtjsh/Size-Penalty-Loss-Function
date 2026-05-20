"""
Tri-modal ADC / DWI / mismatch datasets and DataLoader builders.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.ndimage import label as scipy_label
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from stroke_seg.config.base import DataConfig, TrainConfig
from stroke_seg.data.config_adapter import DatasetRuntimeConfig
from stroke_seg.data.volume_io import load_volume_dhw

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
                 augment=False, config: DatasetRuntimeConfig | None = None,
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
        lo_p = self.config.norm_lo_pct if self.config else 1
        hi_p = self.config.norm_hi_pct if self.config else 99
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
        if np.random.random() < p("aug_flip_prob", 0.5):   # W flip
            adc  = np.flip(adc,  axis=2).copy()
            dwi  = np.flip(dwi,  axis=2).copy()
            mask = np.flip(mask, axis=2).copy()
        if np.random.random() < p("aug_flip_prob", 0.5):   # H flip
            adc  = np.flip(adc,  axis=1).copy()
            dwi  = np.flip(dwi,  axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
        if np.random.random() < 0.3:                         # D flip (conservative)
            adc  = np.flip(adc,  axis=0).copy()
            dwi  = np.flip(dwi,  axis=0).copy()
            mask = np.flip(mask, axis=0).copy()

        # ── Spatial: elastic deformation (v4: re-enabled) ─────────────
        if np.random.random() < p("aug_elastic_prob", 0.15):
            adc, dwi, mask = self._elastic_deform_2d(adc, dwi, mask)

        # ── Spatial: cutout (only on background regions) ──────────────
        if np.random.random() < p("aug_cutout_prob", 0.2):
            adc, dwi = self._cutout_dual(adc, dwi, mask)

        # ── Intensity: SAME parameters for ADC and DWI (v4 fix) ──────
        # This preserves the ratio relationship needed for mismatch computation
        if np.random.random() < p("aug_intensity_prob", 0.4):
            scale = np.random.uniform(0.90, 1.10)
            shift = np.random.uniform(-0.08, 0.08)
            adc = adc * scale + shift
            dwi = dwi * scale + shift
        if np.random.random() < p("aug_noise_prob", 0.4):
            noise_std = np.random.uniform(0.01, 0.05)
            adc = adc + np.random.normal(0, noise_std, adc.shape).astype(np.float32)
            dwi = dwi + np.random.normal(0, noise_std, dwi.shape).astype(np.float32)
        if np.random.random() < p("aug_gamma_prob", 0.3):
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
    bs      = batch_size or config.batch_size

    if augment and use_sampler and config.use_weighted_sampler:
        sampler = build_size_stratified_sampler(mask_paths, config, n_patches)
        shuffle = False

    nw = 0 if sys.platform == "win32" else config.num_workers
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
                         patch_size=config.patch_size,
                         pos_ratio=config.pos_ratio,
                         n_patches=config.n_patches,
                         use_sampler=True)
    small = None
    if config.multi_res_small_prob > 0:
        small = _make_loader(adcs, dwis, masks, config,
                             augment=True,
                             patch_size=config.patch_size_SMALL,
                             pos_ratio=1.0,
                             n_patches=config.n_patches,
                             use_sampler=True)
    return large, small


def make_val_patch_loader(adcs, dwis, masks, config):
    """Val patched loader: pos_ratio=0.0 (fully random), no augmentation."""
    return _make_loader(adcs, dwis, masks, config,
                        augment=False,
                        patch_size=config.patch_size,
                        pos_ratio=config.val_pos_ratio,
                        n_patches=config.val_n_patches,
                        batch_size=config.batch_size,
                        shuffle=False,
                        use_sampler=False)


def make_eval_loader(adcs, dwis, masks, config):
    """Full-volume eval loader (batch_size=1, no augmentation, no patch crop)."""
    return _make_loader(adcs, dwis, masks, config,
                        augment=False,
                        patch_size=(config.image_depth,
                                    config.image_height,
                                    config.image_width),
                        pos_ratio=0.0,
                        n_patches=1,
                        batch_size=1,
                        shuffle=False,
                        use_sampler=False)

class ISLESTriModalDataset(TriModalDataset):
    """ISLES NIfTI loader with fixed (D,H,W) crop/pad."""

    def _target_shape(self):
        if self.config is None:
            return None
        return self.config.target_shape_dhw

    def __getitem__(self, idx):
        vol_idx = idx % len(self.adc_paths)
        target_shape = self._target_shape()
        crop_from = getattr(self.config, "crop_extra_slices_from", "end")

        adc = load_volume_dhw(self.adc_paths[vol_idx], target_shape=target_shape, crop_from=crop_from)
        dwi = load_volume_dhw(self.dwi_paths[vol_idx], target_shape=target_shape, crop_from=crop_from)
        mask = load_volume_dhw(
            self.mask_paths[vol_idx], target_shape=target_shape, is_mask=True, crop_from=crop_from
        )

        lo_p = self.config.norm_lo_pct if self.config else 1
        hi_p = self.config.norm_hi_pct if self.config else 99
        adc = self._normalize_to_unit(adc, lo_p, hi_p)
        dwi = self._normalize_to_unit(dwi, lo_p, hi_p)

        if self.augment:
            adc, dwi, mask = self._augment(adc, dwi, mask)

        adc_p, dwi_p, msk_p = self._extract_patch(adc, dwi, mask)
        adc_p = np.clip(adc_p, 0.0, 1.0)
        dwi_p = np.clip(dwi_p, 0.0, 1.0)
        mismatch_p = np.clip(dwi_p * (1.0 - adc_p), 0.0, 1.0).astype(np.float32)
        image = np.stack([adc_p, dwi_p, mismatch_p], axis=0).copy()
        return {
            "image": torch.from_numpy(image),
            "label": torch.from_numpy(msk_p[np.newaxis].copy()),
        }


def build_isles_size_stratified_sampler(mask_paths, config: DatasetRuntimeConfig, n_patches: int):
    weights = []
    target_shape = config.target_shape_dhw
    crop_from = config.crop_extra_slices_from
    for mask_path in mask_paths:
        mask = load_volume_dhw(mask_path, target_shape=target_shape, is_mask=True, crop_from=crop_from)
        nvox = int(mask.sum())
        if nvox == 0:
            w = 1.0
        elif nvox < 500:
            w = config.lesion_weight_tiny
        elif nvox < 5000:
            w = config.lesion_weight_small
        else:
            w = config.lesion_weight_large
        weights.append(w)
    weights_exp = weights * n_patches
    return WeightedRandomSampler(
        torch.tensor(weights_exp, dtype=torch.float),
        num_samples=len(weights_exp),
        replacement=True,
    )

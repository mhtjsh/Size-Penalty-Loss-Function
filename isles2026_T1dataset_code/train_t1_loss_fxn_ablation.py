"""
train_t1_loss_fxn_ablation.py
==============================
Single 80/10/10 T1 MRI run for loss-function ablation.

Allowed --loss values:
  FSD, DTS, DTF, TFS, TFSD, FD, FS, DT, SD, ST, TF
"""

from __future__ import annotations

# GPU selection must be parsed before CUDA is initialised.
import argparse
import os
import sys

_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--train_gpu", default=None)
_pre_args, _ = _pre_parser.parse_known_args()
_REQUESTED_TRAIN_GPU = _pre_args.train_gpu or os.environ.get("CUDA_VISIBLE_DEVICES", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = _REQUESTED_TRAIN_GPU

import gc
import json
import subprocess
import time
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

from config_t1_loss_fxn_ablation import (
    LOSS_COMBINATIONS,
    VALID_COMBOS,
    BaseT1AblationConfig,
    build_ablation_loss,
    get_base_config,
    normalize_loss_combo,
    print_t1_config,
    set_loss_combo,
)


# =============================================================================
# Manifest builder & standard split
# =============================================================================

def build_t1_manifest(config: BaseT1AblationConfig, refresh: bool = False) -> pd.DataFrame:
    csv_path = Path(config.DATASET_CSV)
    if csv_path.exists() and not refresh:
        df = pd.read_csv(str(csv_path))
        if {"subject", "t1w", "mask"}.issubset(df.columns):
            return df.sort_values("subject").reset_index(drop=True)

    processed_dir = Path(config.PROCESSED_DIR)
    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {processed_dir}")

    rows = []
    for sub_dir in sorted(processed_dir.glob("sub-*")):
        if not sub_dir.is_dir():
            continue
        subject = sub_dir.name
        t1w_file = sub_dir / f"{subject}_T1w.npy"
        mask_file = sub_dir / f"{subject}_mask.npy"
        if t1w_file.exists() and mask_file.exists():
            rows.append({
                "subject": subject,
                "t1w": str(t1w_file.resolve()),
                "mask": str(mask_file.resolve()),
            })

    if not rows:
        raise RuntimeError(f"No processed T1w/mask samples found under {processed_dir}")

    df = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(csv_path), index=False)
    print(f"  Manifest written: {csv_path} ({len(df)} samples)")
    return df


def make_standard_split(
    df: pd.DataFrame,
    config: BaseT1AblationConfig,
    output_dir: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    n = len(df)
    rng = np.random.RandomState(config.SEED)
    perm = rng.permutation(n)
    n_train = int(n * config.TRAIN_RATIO)
    n_val = int(n * config.VAL_RATIO)

    split = np.array(["test"] * n, dtype=object)
    split[perm[:n_train]] = "train"
    split[perm[n_train:n_train + n_val]] = "val"

    split_df = df.copy()
    split_df["split"] = split

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_csv = out_dir / "split_info.csv"
    split_df.to_csv(str(split_csv), index=False)

    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    return train_df, val_df, test_df, str(split_csv)


def paths_from_df(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    return df["t1w"].tolist(), df["mask"].tolist()


# =============================================================================
# Dataset Class
# =============================================================================

def _apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    img_min = img.min()
    img_range = img.max() - img_min + 1e-8
    img_01 = np.clip((img - img_min) / img_range, 0.0, 1.0)
    return np.power(img_01, gamma) * img_range + img_min


class T1Dataset(Dataset):
    def __init__(
        self,
        t1w_paths: list[str],
        mask_paths: list[str],
        augment: bool = False,
        config: BaseT1AblationConfig | None = None,
        patch_size: tuple[int, int, int] = (64, 128, 128),
        pos_ratio: float = 0.7,
        n_patches: int = 10,
    ):
        self.t1w_paths = list(t1w_paths)
        self.mask_paths = list(mask_paths)
        self.augment = augment
        self.config = config
        self.patch_size = patch_size
        self.pos_ratio = pos_ratio
        self.n_patches = n_patches

    def __len__(self) -> int:
        return len(self.t1w_paths) * self.n_patches

    @staticmethod
    def _detect_real_slices(vol: np.ndarray) -> int:
        """Detect how many Z-slices are real (non-padded).

        Padded slices from process_dataset.py are constant 0.0 in Z-normed
        space.  We identify real slices as those with any non-zero std.
        Returns the index of the first padded slice (i.e. count of real slices).
        """
        D = vol.shape[0]
        for z in range(D - 1, -1, -1):
            if vol[z].std() > 1e-7 or np.abs(vol[z]).max() > 1e-7:
                return z + 1
        return D  # all slices look real

    def _normalize_to_unit_padaware(self, vol: np.ndarray, n_real: int,
                                    lo_pct: int = 1, hi_pct: int = 99) -> np.ndarray:
        """Percentile-normalise only the real (non-padded) slices to [0, 1].

        Padded slices (vol[n_real:]) are set to exactly 0.0 so the model
        sees them as true background, not phantom tissue.
        """
        real = vol[:n_real]
        lo = np.percentile(real, lo_pct)
        hi = np.percentile(real, hi_pct)
        real = np.clip(real, lo, hi)
        real = (real - lo) / (hi - lo + 1e-8)
        vol[:n_real] = real
        vol[n_real:] = 0.0  # padded slices stay as true background
        return vol

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        vol_idx = idx % len(self.t1w_paths)
        t1w = np.load(self.t1w_paths[vol_idx]).astype(np.float32)
        mask = np.load(self.mask_paths[vol_idx]).astype(np.float32)

        # Pad mask to 188 slices along Z axis to align with T1w volume
        S = mask.shape[0]
        if S < 188:
            mask = np.pad(mask, ((0, 188 - S), (0, 0), (0, 0)), mode="constant", constant_values=0.0)
        elif S > 188:
            mask = mask[:188]

        mask = (mask > 0).astype(np.float32)

        # Detect how many slices are real tissue vs zero-padding
        n_real = self._detect_real_slices(t1w)

        # Normalise only real slices; padded slices stay at 0.0
        lo_p = self.config.NORM_LO_PCT if self.config else 1
        hi_p = self.config.NORM_HI_PCT if self.config else 99
        t1w = self._normalize_to_unit_padaware(t1w, n_real, lo_p, hi_p)

        if self.augment:
            t1w, mask = self._augment(t1w, mask)

        t1w_p, msk_p = self._extract_patch(t1w, mask)
        t1w_p = np.clip(t1w_p, 0.0, 1.0)

        image = t1w_p[np.newaxis].copy()
        label = msk_p[np.newaxis].copy()

        return {
            "image": torch.from_numpy(image),
            "label": torch.from_numpy(label),
        }

    def _extract_patch(self, t1w: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        D, H, W = t1w.shape
        pd, ph, pw = self.patch_size
        pd = min(pd, D)
        ph = min(ph, H)
        pw = min(pw, W)

        lesion_voxels = np.argwhere(mask > 0)
        use_positive = (np.random.random() < self.pos_ratio and len(lesion_voxels) > 0)

        if use_positive:
            c = lesion_voxels[np.random.randint(len(lesion_voxels))]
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

        s = np.s_[sd:sd + pd, sh:sh + ph, sw:sw + pw]
        return t1w[s], mask[s]

    def _augment(self, t1w: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config

        def p(attr: str, default: float) -> float:
            return getattr(cfg, attr, default) if cfg else default

        # Flips
        if np.random.random() < p("AUG_FLIP_PROB", 0.5):
            t1w = np.flip(t1w, axis=2).copy()
            mask = np.flip(mask, axis=2).copy()
        if np.random.random() < p("AUG_FLIP_PROB", 0.5):
            t1w = np.flip(t1w, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
        if np.random.random() < 0.3:
            t1w = np.flip(t1w, axis=0).copy()
            mask = np.flip(mask, axis=0).copy()

        # Elastic deform
        if np.random.random() < p("AUG_ELASTIC_PROB", 0.15):
            t1w, mask = self._elastic_deform_2d(t1w, mask)

        # Cutout background
        if np.random.random() < p("AUG_CUTOUT_PROB", 0.2):
            t1w = self._cutout(t1w, mask)

        # Intensity modifications
        if np.random.random() < p("AUG_INTENSITY_PROB", 0.4):
            scale = np.random.uniform(0.90, 1.10)
            shift = np.random.uniform(-0.08, 0.08)
            t1w = t1w * scale + shift
        if np.random.random() < p("AUG_NOISE_PROB", 0.4):
            noise_std = np.random.uniform(0.01, 0.05)
            t1w = t1w + np.random.normal(0, noise_std, t1w.shape).astype(np.float32)
        if np.random.random() < p("AUG_GAMMA_PROB", 0.3):
            gamma = np.random.uniform(0.7, 1.5)
            t1w = _apply_gamma(t1w, gamma)

        return np.clip(t1w, 0.0, 1.0), mask

    def _elastic_deform_2d(self, t1w: np.ndarray, mask: np.ndarray, alpha: float = 15, sigma: float = 3) -> tuple[np.ndarray, np.ndarray]:
        D, H, W = t1w.shape
        dx = gaussian_filter(np.random.randn(H, W).astype(np.float32), sigma) * alpha
        dy = gaussian_filter(np.random.randn(H, W).astype(np.float32), sigma) * alpha
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        cy = np.clip(yy + dy, 0, H - 1)
        cx = np.clip(xx + dx, 0, W - 1)
        new_t1w = np.zeros_like(t1w)
        new_msk = np.zeros_like(mask)
        for d in range(D):
            new_t1w[d] = map_coordinates(t1w[d], [cy, cx], order=1, mode="reflect")
            new_msk[d] = map_coordinates(mask[d], [cy, cx], order=0, mode="reflect")
        return new_t1w, new_msk

    def _cutout(self, t1w: np.ndarray, mask: np.ndarray, max_holes: int = 3, max_size: int = 32) -> np.ndarray:
        D, H, W = t1w.shape
        for _ in range(np.random.randint(1, max_holes + 1)):
            h = np.random.randint(8, max_size)
            w = np.random.randint(8, max_size)
            d = np.random.randint(2, min(8, D))
            y = np.random.randint(0, max(1, H - h))
            x = np.random.randint(0, max(1, W - w))
            z = np.random.randint(0, max(1, D - d))
            if mask[z:z+d, y:y+h, x:x+w].sum() == 0:
                t1w[z:z+d, y:y+h, x:x+w] = 0.0
        return t1w


# =============================================================================
# Sampler and Loader builders
# =============================================================================

def build_t1_size_stratified_sampler(mask_paths: list[str], config: BaseT1AblationConfig, n_patches: int) -> WeightedRandomSampler:
    weights = []
    for mask_path in mask_paths:
        mask = np.load(mask_path).astype(np.float32)
        nvox = int(mask.sum())
        if nvox == 0:
            w = 1.0
        elif nvox < 500:
            w = config.LESION_WEIGHT_TINY
        elif nvox < 5000:
            w = config.LESION_WEIGHT_SMALL
        else:
            w = config.LESION_WEIGHT_LARGE
        weights.append(w)

    weights_expanded = weights * n_patches
    return WeightedRandomSampler(
        torch.tensor(weights_expanded, dtype=torch.float),
        num_samples=len(weights_expanded),
        replacement=True,
    )


def _make_loader(
    t1w_paths: list[str],
    mask_paths: list[str],
    config: BaseT1AblationConfig,
    augment: bool,
    patch_size: tuple[int, int, int],
    pos_ratio: float,
    n_patches: int,
    batch_size: int | None = None,
    shuffle: bool = True,
    use_sampler: bool = False,
) -> DataLoader:
    dataset = T1Dataset(
        t1w_paths,
        mask_paths,
        augment=augment,
        config=config,
        patch_size=patch_size,
        pos_ratio=pos_ratio,
        n_patches=n_patches,
    )
    sampler = None
    if augment and use_sampler and config.USE_WEIGHTED_SAMPLER:
        sampler = build_t1_size_stratified_sampler(mask_paths, config, n_patches)
        shuffle = False

    nw = 0 if sys.platform == "win32" else config.NUM_WORKERS
    return DataLoader(
        dataset,
        batch_size=batch_size or config.BATCH_SIZE,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=nw,
        pin_memory=True,
        drop_last=augment,
        persistent_workers=(nw > 0),
    )


def make_train_loaders(t1ws: list[str], masks: list[str], config: BaseT1AblationConfig) -> tuple[DataLoader, DataLoader | None]:
    large = _make_loader(
        t1ws,
        masks,
        config,
        augment=True,
        patch_size=config.PATCH_SIZE,
        pos_ratio=config.POS_RATIO,
        n_patches=config.N_PATCHES,
        use_sampler=True,
    )
    small = None
    if config.MULTI_RES_SMALL_PROB > 0:
        small = _make_loader(
            t1ws,
            masks,
            config,
            augment=True,
            patch_size=config.PATCH_SIZE_SMALL,
            pos_ratio=1.0,
            n_patches=config.N_PATCHES,
            use_sampler=True,
        )
    return large, small


def make_val_patch_loader(t1ws: list[str], masks: list[str], config: BaseT1AblationConfig) -> DataLoader:
    return _make_loader(
        t1ws,
        masks,
        config,
        augment=False,
        patch_size=config.PATCH_SIZE,
        pos_ratio=config.VAL_POS_RATIO,
        n_patches=config.VAL_N_PATCHES,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        use_sampler=False,
    )


def make_eval_loader(t1ws: list[str], masks: list[str], config: BaseT1AblationConfig) -> DataLoader:
    return _make_loader(
        t1ws,
        masks,
        config,
        augment=False,
        patch_size=(config.IMAGE_DEPTH, config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
        pos_ratio=0.0,
        n_patches=1,
        batch_size=1,
        shuffle=False,
        use_sampler=False,
    )


# =============================================================================
# Model: AttentionUNet3D
# =============================================================================

class ResConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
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
        self.proj = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.proj(x)


class ASPP3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gap = F.interpolate(self.b_gap(x), size=x.shape[2:], mode="trilinear", align_corners=False)
        return self.fuse(torch.cat([self.b1(x), self.b2(x), self.b3(x), gap], dim=1))


class AttentionGate3D(nn.Module):
    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int):
        super().__init__()
        self.Wg = nn.Sequential(nn.Conv3d(gate_ch, inter_ch, 1, bias=False),
                                nn.InstanceNorm3d(inter_ch, affine=True))
        self.Ws = nn.Sequential(nn.Conv3d(skip_ch, inter_ch, 1, bias=False),
                                nn.InstanceNorm3d(inter_ch, affine=True))
        self.psi = nn.Sequential(nn.Conv3d(inter_ch, 1, 1, bias=False), nn.Sigmoid())
        self.relu = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        g = self.Wg(gate)
        s = self.Ws(skip)
        if g.shape[2:] != s.shape[2:]:
            g = F.interpolate(g, size=s.shape[2:], mode="trilinear", align_corners=False)
        return skip * self.psi(self.relu(g + s))


class AttentionUNet3D(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 1, base_filters: int = 32, dropout: float = 0.20):
        super().__init__()
        f = base_filters

        self.enc1 = ResConvBlock3D(in_channels, f)
        self.enc2 = ResConvBlock3D(f, f*2, dropout=dropout)
        self.enc3 = ResConvBlock3D(f*2, f*4, dropout=dropout)
        self.enc4 = ResConvBlock3D(f*4, f*8, dropout=dropout)
        self.bottleneck = ASPP3D(f*8, f*16, dropout=dropout * 2)

        self.attn4 = AttentionGate3D(f*16, f*8, f*8)
        self.attn3 = AttentionGate3D(f*8, f*4, f*4)
        self.attn2 = AttentionGate3D(f*4, f*2, f*2)
        self.attn1 = AttentionGate3D(f*2, f, f)

        self.up4 = nn.ConvTranspose3d(f*16, f*8, 2, stride=2)
        self.dec4 = ResConvBlock3D(f*16, f*8, dropout=dropout)
        self.up3 = nn.ConvTranspose3d(f*8, f*4, 2, stride=2)
        self.dec3 = ResConvBlock3D(f*8, f*4, dropout=dropout)
        self.up2 = nn.ConvTranspose3d(f*4, f*2, 2, stride=2)
        self.dec2 = ResConvBlock3D(f*4, f*2, dropout=dropout)
        self.up1 = nn.ConvTranspose3d(f*2, f, 2, stride=2)
        self.dec1 = ResConvBlock3D(f*2, f)

        self.final = nn.Conv3d(f, num_classes, 1)
        self.pool = nn.MaxPool3d(2)

    def _up_attn_cat(self, up_layer: nn.Module, dec_layer: nn.Module, attn_gate: nn.Module, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        d = up_layer(x)
        if d.shape[2:] != skip.shape[2:]:
            d = F.interpolate(d, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return dec_layer(torch.cat([d, attn_gate(x, skip)], dim=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self._up_attn_cat(self.up4, self.dec4, self.attn4, b, e4)
        d3 = self._up_attn_cat(self.up3, self.dec3, self.attn3, d4, e3)
        d2 = self._up_attn_cat(self.up2, self.dec2, self.attn2, d3, e2)
        d1 = self._up_attn_cat(self.up1, self.dec1, self.attn1, d2, e1)

        logits = self.final(d1)
        output = torch.sigmoid(logits)
        return logits, output


def build_model(config: BaseT1AblationConfig) -> AttentionUNet3D:
    model = AttentionUNet3D(
        in_channels=config.IMAGE_CHANNEL,
        num_classes=config.NUM_CLASSES,
        base_filters=config.BASE_FILTERS,
        dropout=config.DROPOUT,
    )
    n = sum(p.numel() for p in model.parameters())
    print(f"  Model : AttentionUNet3D  in_ch={config.IMAGE_CHANNEL}  filters={config.BASE_FILTERS}  params={n/1e6:.2f}M")
    return model


# =============================================================================
# Metrics, Early Stopping, CC postprocessing
# =============================================================================

def dice_score(pred_sigmoid: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, smooth: float = 1e-5) -> torch.Tensor:
    pred_bin = (pred_sigmoid > threshold).float()
    inter = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum()
    return (2.0 * inter + smooth) / (union + smooth)


_6CONN = np.zeros((3, 3, 3), dtype=np.int32)
for ax, idx in [(0, (0,1,1)), (0, (2,1,1)),
                (1, (1,0,1)), (1, (1,2,1)),
                (2, (1,1,0)), (2, (1,1,2))]:
    _6CONN[idx] = 1
_6CONN[1, 1, 1] = 1


def compute_missed_lesion_rate(pred_binary_np: np.ndarray, gt_binary_np: np.ndarray, overlap_threshold: float = 0.1, min_gt_cc_size: int = 10) -> tuple[float, int, int]:
    gt_labeled, n_gt = scipy_label(gt_binary_np.astype(np.uint8), structure=_6CONN)
    if n_gt == 0:
        return 0.0, 0, 0

    missed = 0
    counted = 0
    for cc_idx in range(1, n_gt + 1):
        gt_cc_mask = (gt_labeled == cc_idx)
        gt_cc_size = gt_cc_mask.sum()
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
    def __init__(self, patience: int = 50, min_delta: float = 0.0003):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.best_epoch = 0

    def __call__(self, score: float, epoch: int) -> bool:
        if self.best_score is None or score > self.best_score + self.min_delta:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def remove_small_components(pred_np: np.ndarray, min_size: int = 10) -> np.ndarray:
    if pred_np.sum() == 0:
        return pred_np
    labelled, n = scipy_label(pred_np)
    out = np.zeros_like(pred_np)
    for cid in range(1, n + 1):
        if (labelled == cid).sum() >= min_size:
            out[labelled == cid] = 1
    return out


# =============================================================================
# Trainer
# =============================================================================

class T1AblationTrainer:
    def __init__(self, config: BaseT1AblationConfig):
        self.config = config
        self.device = self._setup_device()
        self.amp_enabled = bool(config.USE_AMP and self.device.type == "cuda")
        self.model = build_model(config).to(self.device)
        self.loss_fn = build_ablation_loss(config.LOSS_COMBO, config)
        print(f"  Loss function    : {self.loss_fn}")

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.scheduler = None
        self.es = (
            EarlyStopping(config.EARLY_STOPPING_PATIENCE, config.EARLY_STOPPING_MIN_DELTA)
            if config.EARLY_STOPPING else None
        )
        self.writer = None
        self.ema_val_score = None

    def _setup_device(self) -> torch.device:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            torch.backends.cudnn.benchmark = True
            props = torch.cuda.get_device_properties(0)
            print(f"\n  GPU : {props.name} ({props.total_memory / 1e9:.1f} GB)")
        else:
            device = torch.device("cpu")
            print("\n  No GPU available, running on CPU")
        return device

    def _train_epoch(self, large_loader, small_loader):
        self.model.train()
        losses, dice_vals = [], []
        active = self.loss_fn.active_keys
        comp_log = {k: [] for k in active}

        large_iter = iter(large_loader)
        small_iter = iter(small_loader) if small_loader else None
        small_prob = getattr(self.config, "MULTI_RES_SMALL_PROB", 0.0)

        pbar = tqdm(range(len(large_loader)), desc="  Train", leave=False, ncols=115)
        for _ in pbar:
            use_small = small_iter is not None and np.random.random() < small_prob
            try:
                batch = next(small_iter) if use_small else next(large_iter)
            except StopIteration:
                if use_small:
                    small_iter = iter(small_loader)
                    batch = next(large_iter)
                else:
                    break

            x = batch["image"].to(self.device)
            y = batch["label"].to(self.device)
            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                logits, pred = self.model(x)
                loss = self.loss_fn(logits, y)

            if not torch.isfinite(loss) or loss.item() > 1e4:
                print(f"\n  Skipping batch: non-finite/large loss={loss.item():.4f}")
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRADIENT_CLIP)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.scheduler and self.config.LR_SCHEDULER == "onecycle":
                self.scheduler.step()

            with torch.no_grad():
                d = dice_score(pred, y)
            losses.append(loss.item())
            dice_vals.append(d.item())
            for key in active:
                comp_log[key].append(self.loss_fn.last_components.get(key, 0.0))

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                dice=f"{d.item():.4f}",
                res="S" if use_small else "L",
            )

        comp_means = {k: float(np.mean(v)) if v else 0.0 for k, v in comp_log.items()}
        print("\n    Components (train) - " + "  ".join(
            f"{k}:{comp_means[k]:.4f}" for k in active
        ))
        return (
            float(np.mean(losses)) if losses else 0.0,
            float(np.mean(dice_vals)) if dice_vals else 0.0,
            comp_means,
        )

    @torch.no_grad()
    def _val_epoch(self, patch_loader, full_loader):
        self.model.eval()
        active = self.loss_fn.active_keys
        patch_losses = []
        comp_log = {k: [] for k in active}

        for batch in tqdm(patch_loader, desc="  Val-L", leave=False, ncols=115):
            x = batch["image"].to(self.device)
            y = batch["label"].to(self.device)
            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                logits, _ = self.model(x)
                loss = self.loss_fn(logits, y)
            patch_losses.append(loss.item())
            for key in active:
                comp_log[key].append(self.loss_fn.last_components.get(key, 0.0))

        val_loss = float(np.mean(patch_losses)) if patch_losses else 0.0
        comp_means = {k: float(np.mean(v)) if v else 0.0 for k, v in comp_log.items()}

        dice_scores = []
        missed_rates = []
        for batch in tqdm(full_loader, desc="  Val-D", leave=False, ncols=115):
            x = batch["image"].to(self.device)
            y = batch["label"]
            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                _, pred = self.model(x)

            pred_bin = (pred[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
            gt_bin = y[0, 0].numpy().astype(np.uint8)
            pred_bin = remove_small_components(pred_bin, min_size=self.config.MIN_CC_SIZE)

            inter = (pred_bin * gt_bin).sum()
            union = pred_bin.sum() + gt_bin.sum()
            dice_scores.append((2.0 * inter + 1e-5) / (union + 1e-5))

            mr, _, _ = compute_missed_lesion_rate(
                pred_bin,
                gt_bin,
                overlap_threshold=self.config.MISSED_OVERLAP_THRESHOLD,
                min_gt_cc_size=self.config.MIN_GT_CC_SIZE,
            )
            missed_rates.append(mr)

        return (
            val_loss,
            float(np.mean(dice_scores)) if dice_scores else 0.0,
            float(np.mean(missed_rates)) if missed_rates else 0.0,
            comp_means,
        )

    def train(self, train_t1ws, train_masks, val_t1ws, val_masks):
        out_dir = Path(self.config.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        log_dir = out_dir / "tensorboard"
        log_dir.mkdir(exist_ok=True)
        self.writer = SummaryWriter(str(log_dir))

        large_loader, small_loader = make_train_loaders(train_t1ws, train_masks, self.config)
        val_patch_loader = make_val_patch_loader(val_t1ws, val_masks, self.config)
        val_full_loader = make_eval_loader(val_t1ws, val_masks, self.config)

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

        active = self.loss_fn.active_keys
        history = {k: [] for k in [
            "train_loss", "train_dice", "val_loss", "val_dice",
            "val_missed_rate", "val_score", "ema_val_score", "lr",
        ] + [f"train_{k}_comp" for k in active] + [f"val_{k}_comp" for k in active]}

        best_score = -1.0
        start_time = time.time()
        header = (
            f"{'Ep':>5} | {'TrLoss':>8} | {'TrDice':>7} | {'VLoss':>8} | "
            f"{'VDice':>7} | {'VMiss':>6} | {'VScore':>7} | {'EMA':>7} | "
            f"{'LR':>10} | {'Time':>5}"
        )
        print(f"\n{header}\n{'-' * len(header)}")

        for epoch in range(1, self.config.EPOCHS + 1):
            t0 = time.time()
            train_loss, train_dice, train_comp = self._train_epoch(large_loader, small_loader)
            val_loss, val_dice, val_missed, val_comp = self._val_epoch(
                val_patch_loader, val_full_loader
            )
            lr = self.optimizer.param_groups[0]["lr"]
            val_score = val_dice - self.config.MISSED_PENALTY_WEIGHT * val_missed
            self.ema_val_score = (
                val_score if self.ema_val_score is None
                else self.config.EMA_DECAY * self.ema_val_score
                + (1.0 - self.config.EMA_DECAY) * val_score
            )

            history["train_loss"].append(train_loss)
            history["train_dice"].append(train_dice)
            history["val_loss"].append(val_loss)
            history["val_dice"].append(val_dice)
            history["val_missed_rate"].append(val_missed)
            history["val_score"].append(val_score)
            history["ema_val_score"].append(self.ema_val_score)
            history["lr"].append(lr)
            for key in active:
                history[f"train_{key}_comp"].append(train_comp.get(key, 0.0))
                history[f"val_{key}_comp"].append(val_comp.get(key, 0.0))

            self.writer.add_scalars("Loss/train_vs_val", {"train": train_loss, "val": val_loss}, epoch)
            self.writer.add_scalars("Dice/train_vs_val", {"train": train_dice, "val": val_dice}, epoch)
            self.writer.add_scalar("Val/missed_rate", val_missed, epoch)
            self.writer.add_scalar("Val/score", val_score, epoch)
            self.writer.add_scalar("Val/ema_score", self.ema_val_score, epoch)
            self.writer.add_scalar("LR", lr, epoch)
            for key in active:
                self.writer.add_scalar(f"TrainComponents/{key}", train_comp.get(key, 0.0), epoch)
                self.writer.add_scalar(f"ValComponents/{key}", val_comp.get(key, 0.0), epoch)

            is_best = self.ema_val_score > best_score
            if is_best:
                best_score = self.ema_val_score
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "val_dice": val_dice,
                    "val_score": val_score,
                    "ema_val_score": self.ema_val_score,
                    "val_missed_rate": val_missed,
                    "in_channels": self.config.IMAGE_CHANNEL,
                    "base_filters": self.config.BASE_FILTERS,
                    "dropout": self.config.DROPOUT,
                    "size_tau": self.config.SIZE_TAU,
                    "size_threshold": int(self.config.SIZE_TAU),
                    "model_id": self.config.MODEL_ID,
                    "loss_combo": self.config.LOSS_COMBO,
                    "target_shape_dhw": [
                        self.config.IMAGE_DEPTH,
                        self.config.IMAGE_HEIGHT,
                        self.config.IMAGE_WIDTH,
                    ],
                    "patch_size": list(self.config.PATCH_SIZE),
                }, str(out_dir / "best_model.pth"))

            if self.config.SAVE_CHECKPOINTS and epoch % self.config.SAVE_EVERY == 0:
                ckpt_dir = out_dir / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "val_dice": val_dice,
                    "ema_val_score": self.ema_val_score,
                }, str(ckpt_dir / f"ckpt_epoch_{epoch:04d}.pth"))

            note = " *" if is_best else ""
            if self.es and self.es.counter > 0:
                note += f" ES{self.es.counter}/{self.es.patience}"
            print(
                f"  {epoch:5d} | {train_loss:8.4f} | {train_dice:7.4f} | "
                f"{val_loss:8.4f} | {val_dice:7.4f} | {val_missed:6.3f} | "
                f"{val_score:7.4f} | {self.ema_val_score:7.4f} | "
                f"{lr:10.2e} | {time.time() - t0:4.1f}s |{note}"
            )

            if self.es and self.es(self.ema_val_score, epoch):
                print(
                    f"\n  Early stopping at epoch {epoch}; "
                    f"best EMA={self.es.best_score:.4f} @ epoch {self.es.best_epoch}"
                )
                break

        self.writer.close()
        np.save(str(out_dir / "history.npy"), history)
        pd.DataFrame({k: v for k, v in history.items() if v}).to_csv(
            str(out_dir / "history.csv"),
            index=False,
        )
        print(
            f"\n  Training complete | best EMA val score={best_score:.4f} | "
            f"elapsed={(time.time() - start_time) / 60.0:.1f} min"
        )
        return history, best_score


# =============================================================================
# Sequential Inference spawning
# =============================================================================

def spawn_infer_t1(config: BaseT1AblationConfig, split_csv: str) -> subprocess.Popen:
    script = str(Path(__file__).parent / "infer_t1_loss_fxn_ablation.py")
    gpu_id = config.INFER_GPU_ID
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    cmd = [
        sys.executable,
        script,
        "--model_dir", config.OUTPUT_DIR,
        "--split_csv", split_csv,
        "--size_tau", str(config.SIZE_TAU),
        "--split", "test",
        "--gpu_id", gpu_id,
    ]
    out_dir = Path(config.OUTPUT_DIR)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=open(str(out_dir / "infer_t1_stdout.log"), "w"),
        stderr=open(str(out_dir / "infer_t1_stderr.log"), "w"),
    )
    print(f"  T1 Inference PID={proc.pid} GPU={gpu_id}")
    print(f"     {' '.join(cmd)}")
    return proc


def _read_inference_json(model_dir: str) -> dict:
    path = Path(model_dir) / "inference" / "inference_summary.json"
    if not path.exists():
        return {}
    with open(str(path)) as f:
        return json.load(f)


def _compute_volume_error(model_dir: str) -> float:
    path = Path(model_dir) / "inference" / "results_test.csv"
    if not path.exists():
        return float("nan")
    try:
        df = pd.read_csv(str(path))
        if "threshold" in df.columns and "dice" in df.columns:
            df = df.loc[df.groupby("sample")["dice"].idxmax()]
        if "gt_vol_ml" not in df.columns or "pred_vol_ml" not in df.columns:
            return float("nan")
        err = np.abs(df["pred_vol_ml"].values - df["gt_vol_ml"].values) / (
            df["gt_vol_ml"].values + 1e-3
        )
        return float(np.nanmean(err))
    except Exception as exc:
        print(f"  Volume error computation failed: {exc}")
        return float("nan")


def write_final_summary(summary: dict, config: BaseT1AblationConfig) -> None:
    infer_j = _read_inference_json(config.OUTPUT_DIR)
    summary["test_dice"] = infer_j.get("best_mean_dice", float("nan"))
    summary["best_threshold"] = infer_j.get("best_threshold", float("nan"))
    threshold_table = infer_j.get("threshold_table", [])
    if threshold_table:
        best_row = max(threshold_table, key=lambda r: r.get("mean_dice", 0))
        summary["test_detection_rate"] = best_row.get("mean_detection", float("nan"))
    else:
        summary["test_detection_rate"] = float("nan")
    summary["test_vol_err"] = _compute_volume_error(config.OUTPUT_DIR)

    out_dir = Path(config.OUTPUT_DIR)
    with open(str(out_dir / "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    root_csv = Path(config.OUTPUT_BASE) / "t1_ablation_summary.csv"
    root_csv.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([summary])
    if root_csv.exists():
        prev = pd.read_csv(str(root_csv))
        prev = prev[prev["loss_combo"] != config.LOSS_COMBO]
        row_df = pd.concat([prev, row_df], ignore_index=True)
    row_df.to_csv(str(root_csv), index=False)
    print(f"\n  Summary written: {out_dir / 'training_summary.json'}")
    print(f"  Aggregate CSV   : {root_csv}")


# =============================================================================
# Pre-training data sanity checks
# =============================================================================

def _run_data_sanity_checks(
    train_t1ws: list[str],
    train_masks: list[str],
    val_t1ws: list[str],
    val_masks: list[str],
    config: BaseT1AblationConfig,
    n_samples: int = 5,
) -> None:
    """Diagnostic checks on raw data + normalisation pipeline.

    Runs before training to catch data issues early.  Checks:
      1. Image/mask shape consistency
      2. Padding detection correctness
      3. Post-normalisation intensity range
      4. Padded slices are truly 0.0 after normalisation
      5. Mask lesion presence
      6. One forward-pass through the dataset __getitem__
    """
    print("\n" + "=" * 78)
    print("  DATA SANITY CHECKS")
    print("=" * 78)

    all_t1ws = train_t1ws + val_t1ws
    all_masks = train_masks + val_masks
    labels = ["train"] * len(train_t1ws) + ["val"] * len(val_t1ws)

    rng = np.random.RandomState(42)
    indices = rng.choice(len(all_t1ws), size=min(n_samples, len(all_t1ws)), replace=False)

    errors = []
    warnings = []

    for i, idx in enumerate(indices):
        t1w_path = all_t1ws[idx]
        mask_path = all_masks[idx]
        split = labels[idx]
        name = Path(t1w_path).parent.name

        t1w = np.load(t1w_path).astype(np.float32)
        mask = np.load(mask_path).astype(np.float32)

        print(f"\n  [{i+1}/{len(indices)}] {name} ({split})")
        print(f"    T1w  shape: {t1w.shape}  dtype: {t1w.dtype}  "
              f"range: [{t1w.min():.3f}, {t1w.max():.3f}]  "
              f"mean: {t1w.mean():.3f}  std: {t1w.std():.3f}")
        print(f"    Mask shape: {mask.shape}  dtype: {mask.dtype}  "
              f"unique: {np.unique(mask).tolist()}  sum: {mask.sum():.0f}")

        # Check 1: Image should be 188x256x256 (Z-padded by process_dataset.py)
        if t1w.shape != (188, 256, 256):
            errors.append(f"{name}: T1w shape {t1w.shape} != (188, 256, 256)")

        # Check 2: Mask should be <= 188 in Z
        if mask.shape[0] > 188:
            errors.append(f"{name}: Mask Z={mask.shape[0]} > 188")
        if mask.shape[1:] != (256, 256):
            errors.append(f"{name}: Mask spatial {mask.shape[1:]} != (256, 256)")

        # Check 3: Detect padding and verify it's zero
        n_real = T1Dataset._detect_real_slices(t1w)
        n_padded = t1w.shape[0] - n_real
        print(f"    Padding: {n_real} real slices, {n_padded} padded slices")

        if n_padded > 0:
            pad_max = np.abs(t1w[n_real:]).max()
            if pad_max > 1e-7:
                errors.append(f"{name}: Padded slices not zero! max={pad_max:.6f}")
            else:
                print(f"    ✅ Padded slices confirmed zero (max={pad_max:.2e})")

        # Check 4: Verify normalisation produces sane output
        t1w_copy = t1w.copy()
        lo_p = config.NORM_LO_PCT
        hi_p = config.NORM_HI_PCT

        # Apply the same normalisation as the dataset
        real = t1w_copy[:n_real]
        lo = np.percentile(real, lo_p)
        hi = np.percentile(real, hi_p)
        real = np.clip(real, lo, hi)
        real = (real - lo) / (hi - lo + 1e-8)
        t1w_copy[:n_real] = real
        t1w_copy[n_real:] = 0.0

        real_min = t1w_copy[:n_real].min()
        real_max = t1w_copy[:n_real].max()
        real_mean = t1w_copy[:n_real].mean()
        pad_max_after = np.abs(t1w_copy[n_real:]).max() if n_padded > 0 else 0.0

        print(f"    After norm: real=[{real_min:.4f}, {real_max:.4f}] "
              f"mean={real_mean:.4f}  pad_max={pad_max_after:.2e}")

        if real_max < 0.5:
            warnings.append(f"{name}: Normalised real-slice max only {real_max:.3f}")
        if real_min > 0.3:
            warnings.append(f"{name}: Normalised real-slice min is {real_min:.3f} (expected ~0)")
        if pad_max_after > 1e-7:
            errors.append(f"{name}: Pad slices non-zero after norm! max={pad_max_after:.2e}")

        # Check 5: Mask has lesion voxels
        if mask.sum() == 0:
            warnings.append(f"{name}: Mask is all-zero (no lesion)")
        else:
            print(f"    ✅ Mask has {int(mask.sum())} lesion voxels")

        # Check 6: Mask Z <= n_real (lesion only in real slices)
        mask_binary = (mask > 0)
        if mask_binary.shape[0] <= n_real:
            if mask_binary.sum() > 0:
                lesion_z_max = np.where(mask_binary.any(axis=(1, 2)))[0].max()
                if lesion_z_max >= n_real:
                    errors.append(f"{name}: Lesion at Z={lesion_z_max} >= n_real={n_real}")
                else:
                    print(f"    ✅ All lesion voxels in real slices (max_z={lesion_z_max})")

    # Check 7: Spot-check one __getitem__ call
    print(f"\n  Spot-checking T1Dataset.__getitem__(0) ...")
    try:
        ds = T1Dataset(
            [train_t1ws[0]], [train_masks[0]],
            augment=False, config=config,
            patch_size=config.PATCH_SIZE,
            pos_ratio=0.5, n_patches=1,
        )
        sample = ds[0]
        img = sample["image"]
        lbl = sample["label"]
        print(f"    image: shape={img.shape}  range=[{img.min():.4f}, {img.max():.4f}]  "
              f"mean={img.mean():.4f}")
        print(f"    label: shape={lbl.shape}  unique={lbl.unique().tolist()}  "
              f"sum={lbl.sum():.0f}")
        if img.max() > 1.0 + 1e-5 or img.min() < -1e-5:
            errors.append(f"__getitem__ image out of [0,1]: [{img.min():.4f}, {img.max():.4f}]")
        else:
            print(f"    ✅ Image patch in [0, 1] range")
    except Exception as e:
        errors.append(f"__getitem__ failed: {e}")

    # Summary
    print(f"\n  {'─' * 60}")
    if warnings:
        print(f"  ⚠️  WARNINGS ({len(warnings)}):")
        for w in warnings:
            print(f"    - {w}")
    if errors:
        print(f"  ❌ ERRORS ({len(errors)}):")
        for e in errors:
            print(f"    - {e}")
        print(f"\n  ABORTING: Fix the above data errors before training.")
        sys.exit(1)
    else:
        print(f"  ✅ All data sanity checks passed ({len(indices)} samples checked)")
    print("=" * 78 + "\n")


# =============================================================================
# Main entry point
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="T1 single-split loss ablation")
    parser.add_argument("--loss", required=True, help=f"One of: {VALID_COMBOS}")
    parser.add_argument("--train_gpu", default=None, help="Physical GPU ID for training")
    parser.add_argument("--infer_gpu", default=None, help="Physical GPU ID for inference")
    parser.add_argument("--infer_gpu_fb", default=None, help="Fallback inference GPU")
    parser.add_argument("--processed_dir", default=None, help="Override Processed_Dir")
    parser.add_argument("--dataset_csv", default=None, help="Override manifest CSV path")
    parser.add_argument("--output_base", default=None, help="Override output root")
    parser.add_argument("--refresh_csv", action="store_true", help="Rebuild T1 manifest CSV")
    parser.add_argument("--no_infer", action="store_true", help="Skip running inference script")
    parser.add_argument("--compile_only", action="store_true", help="Only refresh summary from existing inference")
    parser.add_argument("--sanity", action="store_true", help="2-epoch small-batch smoke test")
    parser.add_argument("--epochs", type=int, default=None, help="Override EPOCHS")
    parser.add_argument("--batch_size", type=int, default=None, help="Override BATCH_SIZE")
    parser.add_argument("--num_workers", type=int, default=None, help="Override NUM_WORKERS")
    return parser.parse_args()


def main():
    args = parse_args()
    combo = normalize_loss_combo(args.loss)

    config = get_base_config()
    if args.processed_dir:
        config.PROCESSED_DIR = args.processed_dir
    if args.dataset_csv:
        config.DATASET_CSV = args.dataset_csv
    if args.output_base:
        config.OUTPUT_BASE = args.output_base
    set_loss_combo(config, combo)

    if args.infer_gpu is not None:
        config.INFER_GPU_ID = args.infer_gpu
    if args.infer_gpu_fb is not None:
        config.INFER_GPU_FB = args.infer_gpu_fb
    config.TRAIN_GPU_ID = os.environ.get("CUDA_VISIBLE_DEVICES", _REQUESTED_TRAIN_GPU)

    if args.epochs is not None:
        config.EPOCHS = args.epochs
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.num_workers is not None:
        config.NUM_WORKERS = args.num_workers
    if args.sanity:
        config.EPOCHS = 2
        config.SAVE_CHECKPOINTS = False
        config.EARLY_STOPPING = False
        config.N_PATCHES = 2
        config.VAL_N_PATCHES = 2
        config.BATCH_SIZE = 4
        config.NUM_WORKERS = min(config.NUM_WORKERS, 4)
        print("\n  SANITY MODE - 2 epochs, small batches\n")

    df = build_t1_manifest(config, refresh=args.refresh_csv)
    train_df, val_df, test_df, split_csv = make_standard_split(df, config, config.OUTPUT_DIR)
    train_t1ws, train_masks = paths_from_df(train_df)
    val_t1ws, val_masks = paths_from_df(val_df)

    print("\n" + "=" * 78)
    print("  T1 MRI LOSS ABLATION - SINGLE 80/10/10 SPLIT")
    print(f"  Loss combo   : {config.LOSS_COMBO}")
    print(f"  Allowed      : {VALID_COMBOS}")
    print(f"  Split CSV    : {split_csv}")
    print(f"  Output dir   : {config.OUTPUT_DIR}")
    print(f"  Train GPU    : {os.environ.get('CUDA_VISIBLE_DEVICES', '?')}")
    print(f"  Infer GPU    : {config.INFER_GPU_ID} (fb={config.INFER_GPU_FB})")
    print("=" * 78)
    print_t1_config(config, len(train_df), len(val_df), len(test_df))

    # ── Diagnostic sanity checks on data before training ──────────────
    _run_data_sanity_checks(train_t1ws, train_masks, val_t1ws, val_masks, config)

    if args.compile_only:
        summary_path = Path(config.OUTPUT_DIR) / "training_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"No training_summary.json found at {summary_path}")
        with open(str(summary_path)) as f:
            summary = json.load(f)
        write_final_summary(summary, config)
        return

    wall_start = time.time()
    try:
        trainer = T1AblationTrainer(config)
        history, best_score = trainer.train(
            train_t1ws,
            train_masks,
            val_t1ws,
            val_masks,
        )
    except Exception:
        print(f"\n  Training failed for loss={config.LOSS_COMBO}")
        traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
        raise

    summary = {
        "loss_combo": config.LOSS_COMBO,
        "model_id": config.MODEL_ID,
        "best_ema_val_score": float(best_score),
        "final_val_dice": float(history["val_dice"][-1]) if history["val_dice"] else 0.0,
        "final_val_missed": float(history["val_missed_rate"][-1]) if history["val_missed_rate"] else 0.0,
        "best_val_dice": float(max(history["val_dice"])) if history["val_dice"] else 0.0,
        "total_epochs": len(history["train_loss"]),
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "split_csv": split_csv,
        "test_dice": float("nan"),
        "test_detection_rate": float("nan"),
        "test_vol_err": float("nan"),
        "best_threshold": float("nan"),
    }
    summary_path = Path(config.OUTPUT_DIR) / "training_summary.json"
    with open(str(summary_path), "w") as f:
        json.dump(summary, f, indent=2)

    del trainer
    torch.cuda.empty_cache()
    gc.collect()

    if not args.sanity and not args.no_infer:
        print(f"\n  Running T1 inference step")
        proc = spawn_infer_t1(config, split_csv)
        proc.wait()
        status = "ok" if proc.returncode == 0 else "failed"
        print(f"     infer PID={proc.pid} exit={proc.returncode} ({status})")

    write_final_summary(summary, config)
    print(
        f"\n  COMPLETE loss={config.LOSS_COMBO} "
        f"wall_time={(time.time() - wall_start) / 60.0:.1f} min"
    )


if __name__ == "__main__":
    main()

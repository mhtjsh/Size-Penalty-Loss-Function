"""
infer_t1_loss_fxn_ablation.py
=============================
Unified post-training inference and evaluation for T1 weighted MRI ablation models.
Loads T1w volumes, pads masks, runs sliding window TTA inference, sweeps thresholds,
and generates quantitative summaries and slice visualizations.
"""

import argparse
import os
import sys
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import label as scipy_label

# ── GPU must be set BEFORE any CUDA call ──────────────────────────────────
def _setup_gpu(gpu_id_str: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id_str
    print(f"  Inference GPU → physical GPU {gpu_id_str} (mapped to cuda:0)")


# =============================================================================
# Preprocessing
# =============================================================================

def _detect_real_slices(vol: np.ndarray) -> int:
    """Detect how many Z-slices are real (non-padded).

    Padded slices from process_dataset.py are constant 0.0 in Z-normed space.
    We scan from the end and find the first slice with non-trivial content.
    Returns the index of the first padded slice (i.e. count of real slices).
    """
    D = vol.shape[0]
    for z in range(D - 1, -1, -1):
        if vol[z].std() > 1e-7 or np.abs(vol[z]).max() > 1e-7:
            return z + 1
    return D  # all slices look real


def normalize_to_unit_padaware(vol: np.ndarray, lo_pct: int = 1, hi_pct: int = 99) -> np.ndarray:
    """Percentile-normalise only the real (non-padded) slices to [0, 1].

    Padded slices are set to exactly 0.0 so the model sees them as true
    background, not phantom tissue.
    """
    n_real = _detect_real_slices(vol)
    real = vol[:n_real]
    lo = np.percentile(real, lo_pct)
    hi = np.percentile(real, hi_pct)
    real = np.clip(real, lo, hi)
    real = (real - lo) / (hi - lo + 1e-8)
    vol[:n_real] = real
    vol[n_real:] = 0.0
    return vol


def preprocess_volume(t1w_path: str, lo_pct: int = 1, hi_pct: int = 99):
    t1w_raw = np.load(t1w_path).astype(np.float32)
    t1w_01 = normalize_to_unit_padaware(t1w_raw, lo_pct, hi_pct)
    image = t1w_01[np.newaxis]  # (1, D, H, W)
    image_tensor = torch.from_numpy(image).unsqueeze(0)  # (1, 1, D, H, W)
    return image_tensor, t1w_01


# =============================================================================
# Model architecture definition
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


def load_model_from_checkpoint(model_dir: str, device: torch.device):
    ckpt_path = Path(model_dir) / "best_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint found at: {ckpt_path}")

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)

    in_ch = ckpt.get("in_channels", 1)
    filters = ckpt.get("base_filters", 32)
    dropout = ckpt.get("dropout", 0.20)
    size_tau = ckpt.get("size_tau", 600.0)
    ep = ckpt.get("epoch", "?")
    vd = ckpt.get("val_dice", None)

    model = AttentionUNet3D(in_channels=in_ch, num_classes=1, base_filters=filters, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    print(f"  ✅ Loaded checkpoint: {ckpt_path}")
    print(f"     epoch={ep}  val_dice={f'{vd:.4f}' if vd is not None else '?'}")
    print(f"     in_ch={in_ch}  filters={filters}  dropout={dropout}  size_tau={size_tau}")
    return model, size_tau


# =============================================================================
# Sliding Window Inference + TTA
# =============================================================================

def _gauss_weight(size, sigma=0.4):
    axes = [np.linspace(-1, 1, s) for s in size]
    grids = np.meshgrid(*axes, indexing="ij")
    w = np.exp(-0.5 * sum(g**2 for g in grids) / sigma**2)
    return np.clip(w, w.max() * 0.01, None).astype(np.float32)


@torch.no_grad()
def sliding_window_inference(model, image_tensor, patch_size, overlap=0.75, device="cuda", use_amp=True):
    _, _, D, H, W = image_tensor.shape
    pd, ph, pw = patch_size

    stride_d = max(1, int(pd * (1 - overlap)))
    stride_h = max(1, int(ph * (1 - overlap)))
    stride_w = max(1, int(pw * (1 - overlap)))

    weight = torch.from_numpy(_gauss_weight((pd, ph, pw))).to(device)
    weight = weight.unsqueeze(0).unsqueeze(0)
    pred_acc = torch.zeros(1, 1, D, H, W, device=device)
    count_acc = torch.zeros(1, 1, D, H, W, device=device)

    def starts(total, patch, stride):
        s = list(range(0, total - patch + 1, stride))
        if not s or s[-1] + patch < total:
            s.append(max(0, total - patch))
        return s

    for sd in starts(D, pd, stride_d):
        for sh in starts(H, ph, stride_h):
            for sw in starts(W, pw, stride_w):
                patch = image_tensor[:, :, sd:sd+pd, sh:sh+ph, sw:sw+pw]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    _, p = model(patch)
                pred_acc[:, :, sd:sd+pd, sh:sh+ph, sw:sw+pw] += p * weight
                count_acc[:, :, sd:sd+pd, sh:sh+ph, sw:sw+pw] += weight

    return pred_acc / (count_acc + 1e-8)


@torch.no_grad()
def sliding_window_tta(model, image_tensor, patch_size, overlap=0.75, device="cuda", use_amp=True):
    axes_list = [[], [2], [3], [4], [2, 3], [2, 4], [3, 4], [2, 3, 4]]
    pred_sum = None
    for axes in axes_list:
        x_f = image_tensor.clone()
        for ax in axes:
            x_f = torch.flip(x_f, dims=[ax])
        pred = sliding_window_inference(model, x_f, patch_size, overlap=overlap, device=device, use_amp=use_amp)
        for ax in axes:
            pred = torch.flip(pred, dims=[ax])
        pred_sum = pred if pred_sum is None else pred_sum + pred
    return pred_sum / len(axes_list)


def remove_small_components(pred_np: np.ndarray, min_size: int = 5) -> np.ndarray:
    if pred_np.sum() == 0:
        return pred_np
    labelled, n = scipy_label(pred_np)
    out = np.zeros_like(pred_np)
    for cid in range(1, n + 1):
        if (labelled == cid).sum() >= min_size:
            out[labelled == cid] = 1
    return out


def infer_one_sample(model, image_tensor, patch_size, overlap, device, use_amp, use_tta):
    image_tensor = image_tensor.to(device)
    if use_tta:
        prob_map = sliding_window_tta(model, image_tensor, patch_size, overlap=overlap, device=str(device), use_amp=use_amp)
    else:
        prob_map = sliding_window_inference(model, image_tensor, patch_size, overlap=overlap, device=str(device), use_amp=use_amp)
    return prob_map[0, 0].cpu().numpy()


# =============================================================================
# Evaluation Metrics
# =============================================================================

def compute_dice(pred_bin: np.ndarray, gt_bin: np.ndarray, smooth: float = 1e-5) -> float:
    inter = (pred_bin * gt_bin).sum()
    union = pred_bin.sum() + gt_bin.sum()
    return float((2.0 * inter + smooth) / (union + smooth))


def compute_lesion_detection(pred_bin: np.ndarray, gt_bin: np.ndarray, min_overlap: int = 1) -> dict:
    gt_lab, n_gt = scipy_label(gt_bin.astype(np.uint8))
    pred_lab, n_pred = scipy_label(pred_bin.astype(np.uint8))

    detected = 0
    for cid in range(1, n_gt + 1):
        if (pred_bin[gt_lab == cid] > 0).sum() >= min_overlap:
            detected += 1

    false_pos = 0
    for cid in range(1, n_pred + 1):
        if (gt_bin[pred_lab == cid] > 0).sum() == 0:
            false_pos += 1

    return {
        "n_gt_lesions": n_gt,
        "n_detected": detected,
        "n_missed": n_gt - detected,
        "detection_rate": detected / max(n_gt, 1),
        "n_pred_lesions": n_pred,
        "n_false_pos": false_pos,
    }


def compute_volume_ml(binary: np.ndarray, voxel_vol_ml: float = 0.00484) -> float:
    return float(binary.sum()) * voxel_vol_ml


def evaluate_sample_at_threshold(prob_map: np.ndarray, gt_np: np.ndarray, threshold: float, min_cc_size: int, voxel_vol_ml: float = 0.00484) -> dict:
    pred_raw = (prob_map > threshold).astype(np.uint8)
    pred_filt = remove_small_components(pred_raw, min_size=min_cc_size)

    dice = compute_dice(pred_filt, gt_np)
    det = compute_lesion_detection(pred_filt, gt_np)
    pred_vol = compute_volume_ml(pred_filt, voxel_vol_ml)
    gt_vol = compute_volume_ml(gt_np, voxel_vol_ml)

    pred_mask_bool = pred_filt.astype(bool)
    mean_conf = float(prob_map[pred_mask_bool].mean()) if pred_mask_bool.any() else 0.0

    return {
        "threshold": threshold,
        "dice": round(dice, 4),
        "detection_rate": round(det["detection_rate"], 4),
        "n_gt_lesions": det["n_gt_lesions"],
        "n_detected": det["n_detected"],
        "n_missed": det["n_missed"],
        "n_pred_lesions": det["n_pred_lesions"],
        "n_false_pos": det["n_false_pos"],
        "gt_vol_ml": round(gt_vol, 3),
        "pred_vol_ml": round(pred_vol, 3),
        "mean_pred_confidence": round(mean_conf, 4),
    }


# =============================================================================
# Plotting
# =============================================================================

def plot_training_curves(history_csv: str, out_dir: Path):
    if not Path(history_csv).exists():
        print(f"  ⚠️  history.csv not found: {history_csv}")
        return
    try:
        df = pd.read_csv(history_csv)
        epochs = range(1, len(df) + 1)

        fig = plt.figure(figsize=(16, 14))
        gs = fig.add_gridspec(3, 2, hspace=0.45, wspace=0.32)

        # Total Loss
        ax = fig.add_subplot(gs[0, 0])
        ax.plot(epochs, df["train_loss"], label="train", linewidth=1.5)
        ax.plot(epochs, df["val_loss"], label="val", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Total Loss")
        ax.set_title("Total Loss")
        ax.legend()
        ax.grid(alpha=0.3)

        # Dice
        ax = fig.add_subplot(gs[0, 1])
        ax.plot(epochs, df["train_dice"], label="train", linewidth=1.5)
        ax.plot(epochs, df["val_dice"], label="val", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Dice")
        ax.set_title("Dice Score")
        ax.legend()
        ax.grid(alpha=0.3)

        # Train Components
        ax = fig.add_subplot(gs[1, 0])
        for col, lbl in [("train_dice_comp", "dice"), ("train_tversky_comp", "tversky"),
                          ("train_focal_comp", "focal"), ("train_size_comp", "size")]:
            if col in df.columns:
                ax.plot(epochs, df[col], label=lbl, linewidth=1.2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Component Loss (unweighted)")
        ax.set_title("Train Loss Components")
        ax.legend()
        ax.grid(alpha=0.3)

        # Val Components
        ax = fig.add_subplot(gs[1, 1])
        for col, lbl in [("val_dice_comp", "dice"), ("val_tversky_comp", "tversky"),
                          ("val_focal_comp", "focal"), ("val_size_comp", "size")]:
            if col in df.columns:
                ax.plot(epochs, df[col], label=lbl, linewidth=1.2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Component Loss (unweighted)")
        ax.set_title("Val Loss Components")
        ax.legend()
        ax.grid(alpha=0.3)

        # Composite Val Score
        ax = fig.add_subplot(gs[2, 0])
        if "val_score" in df.columns:
            ax.plot(epochs, df["val_score"], label="val_score (raw)", linewidth=1.2, alpha=0.5)
        if "ema_val_score" in df.columns:
            ax.plot(epochs, df["ema_val_score"], label="ema_val_score", linewidth=2.0, color="#d62728")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score (Dice - 0.3 * missed_rate)")
        ax.set_title("Composite Val Score")
        ax.legend()
        ax.grid(alpha=0.3)

        # Learning Rate
        ax = fig.add_subplot(gs[2, 1])
        if "lr" in df.columns:
            ax.semilogy(epochs, df["lr"], linewidth=1.5, color="#8c564b")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate (log)")
        ax.set_title("Learning Rate Schedule")
        ax.grid(alpha=0.3)

        fig.suptitle("Training Curves — T1 Loss Function Ablation", fontsize=13, y=0.995)
        fig_path = out_dir / "training_curves.png"
        fig.savefig(str(fig_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  📈 Training curves → {fig_path}")
    except Exception as e:
        print(f"  ⚠️  Could not plot training curves: {e}")
        traceback.print_exc()


def plot_threshold_sweep(results_df: pd.DataFrame, size_tau: float, out_dir: Path):
    try:
        thresholds = sorted(results_df["threshold"].unique())
        metrics = ["dice", "detection_rate", "n_false_pos", "gt_vol_ml"]
        titles = ["Mean Dice", "Mean Detection Rate", "Mean False Positives", "GT Volume (mL)"]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"T1 Loss Ablation (τ_s={size_tau:.0f}) — Post-hoc Threshold Sweep", fontsize=13)

        for ax, metric, title in zip(axes.flat, metrics, titles):
            means = [results_df[results_df["threshold"] == t][metric].mean() for t in thresholds]
            stds = [results_df[results_df["threshold"] == t][metric].std() for t in thresholds]
            ax.errorbar(thresholds, means, yerr=stds, marker="o", capsize=4, linewidth=1.8)
            ax.set_xlabel("Binarisation threshold τ")
            ax.set_ylabel(metric)
            ax.set_title(title)
            ax.set_xticks(thresholds)
            ax.grid(alpha=0.3)

            best_idx = int(np.argmax(means) if metric in ("dice", "detection_rate") else np.argmin(means))
            ax.axvline(thresholds[best_idx], color="red", linestyle="--", alpha=0.5, label=f"best τ={thresholds[best_idx]}")
            ax.legend(fontsize=8)

        plt.tight_layout()
        fig_path = out_dir / "threshold_sweep.png"
        fig.savefig(str(fig_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  📊 Threshold sweep plot → {fig_path}")
    except Exception as e:
        print(f"  ⚠️  Could not plot threshold sweep: {e}")


def plot_slice_inference(name: str, t1w_01: np.ndarray, prob_map: np.ndarray, pred_bin: np.ndarray, gt_np: np.ndarray, threshold: float, metrics: dict, out_dir: Path) -> None:
    try:
        # Select active slices
        active = [z for z in range(gt_np.shape[0]) if gt_np[z].any() or pred_bin[z].any()]
        if not active:
            D = gt_np.shape[0]
            active = list(range(D // 4, 3 * D // 4))

        MAX_VIS_SLICES = 12
        if len(active) > MAX_VIS_SLICES:
            idx = np.round(np.linspace(0, len(active) - 1, MAX_VIS_SLICES)).astype(int)
            slices = [active[i] for i in idx]
        else:
            slices = active

        n_rows = len(slices)
        n_cols = 5
        col_labels = ["T1w Image", "Prob-map", f"Pred (τ={threshold})", "GT Mask", "T1w + Overlay"]

        fig_h = max(2.0 * n_rows, 4)
        fig_w = 2.4 * n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

        dice = metrics.get("dice", float("nan"))
        pv = metrics.get("pred_vol_ml", 0.0)
        gv = metrics.get("gt_vol_ml", 0.0)

        fig.suptitle(f"{name}  |  τ={threshold}  |  Dice={dice:.4f}  |  GT={gv:.2f} mL  Pred={pv:.2f} mL", fontsize=9, y=1.01)

        for c, lbl in enumerate(col_labels):
            axes[0, c].set_title(lbl, fontsize=7, pad=2)

        for row_idx, z in enumerate(slices):
            t1_s = t1w_01[z]
            prob_s = prob_map[z]
            pred_s = pred_bin[z]
            gt_s = gt_np[z]

            def _show(ax, img, cmap, vmin=0, vmax=1):
                ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")
                ax.set_xticks([])
                ax.set_yticks([])

            _show(axes[row_idx, 0], t1_s, "gray")
            _show(axes[row_idx, 1], prob_s, "plasma")

            # Prediction (red on black)
            pred_rgba = np.zeros((*pred_s.shape, 4), dtype=np.float32)
            pred_rgba[pred_s == 1] = [1.0, 0.2, 0.2, 1.0]
            axes[row_idx, 2].imshow(np.zeros_like(pred_s), cmap="gray", vmin=0, vmax=1, aspect="equal")
            axes[row_idx, 2].imshow(pred_rgba, interpolation="nearest", aspect="equal")
            axes[row_idx, 2].set_xticks([]); axes[row_idx, 2].set_yticks([])

            # GT (green on black)
            gt_rgba = np.zeros((*gt_s.shape, 4), dtype=np.float32)
            gt_rgba[gt_s == 1] = [0.2, 1.0, 0.2, 1.0]
            axes[row_idx, 3].imshow(np.zeros_like(gt_s), cmap="gray", vmin=0, vmax=1, aspect="equal")
            axes[row_idx, 3].imshow(gt_rgba, interpolation="nearest", aspect="equal")
            axes[row_idx, 3].set_xticks([]); axes[row_idx, 3].set_yticks([])

            # Overlay
            ax_ov = axes[row_idx, 4]
            ax_ov.imshow(t1_s, cmap="gray", vmin=0, vmax=1, interpolation="nearest", aspect="equal")
            if gt_s.any():
                ax_ov.contour(gt_s, levels=[0.5], colors=["#00ff00"], linewidths=0.8)
            if pred_s.any():
                ax_ov.contour(pred_s, levels=[0.5], colors=["#ff4444"], linewidths=0.8)
            ax_ov.set_xticks([]); ax_ov.set_yticks([])

            axes[row_idx, 0].set_ylabel(f"z={z}", fontsize=6, rotation=0, labelpad=18, va="center")

        handles = [
            mpatches.Patch(color="#00ff00", label="GT"),
            mpatches.Patch(color="#ff4444", label="Pred"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))

        plt.tight_layout(rect=[0, 0.02, 1, 1])
        tau_str = str(threshold).replace(".", "")
        fig_path = out_dir / f"{name}_slices_tau{tau_str}.png"
        fig.savefig(str(fig_path), dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"    🖼  Slice grid  → {fig_path.name}")
    except Exception as e:
        print(f"  ⚠️  Could not plot slice inference for {name}: {e}")
        traceback.print_exc()


# =============================================================================
# Main
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="T1 model evaluation and inference")
    parser.add_argument("--model_dir", required=True, help="Directory containing best_model.pth")
    parser.add_argument("--split_csv", required=True, help="split_info.csv path")
    parser.add_argument("--split", default="test", help="split column value: train, val, test")
    parser.add_argument("--gpu_id", default="0", help="GPU physical index")
    parser.add_argument("--size_tau", type=float, default=600.0, help="Continuous size penalty tau")
    parser.add_argument("--no_slice_vis", action="store_true", help="Skip slice PNG generation")
    return parser.parse_args()


def main():
    args = parse_args()
    _setup_gpu(args.gpu_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Using device: {device}")

    # Load model and settings
    model, size_tau = load_model_from_checkpoint(args.model_dir, device)

    # Read split CSV
    df = pd.read_csv(args.split_csv)
    if "split" not in df.columns:
        raise ValueError("split column not found in split_csv")
    df_eval = df[df["split"] == args.split].reset_index(drop=True)
    print(f"  Loaded {len(df_eval)} samples for split='{args.split}'")

    if len(df_eval) == 0:
        print(f"  ⚠️  No samples to evaluate for split='{args.split}'!")
        return

    # Patch size from checkpoint metadata or default
    patch_size = (64, 128, 128)
    overlap = 0.75
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    min_cc_size = 5

    out_dir = Path(args.model_dir) / "inference"
    out_dir.mkdir(exist_ok=True, parents=True)
    vis_dir = out_dir / "slice_vis"
    if not args.no_slice_vis:
        vis_dir.mkdir(exist_ok=True)

    results = []

    for idx, row in df_eval.iterrows():
        subject = row["subject"]
        t1w_path = row["t1w"]
        mask_path = row["mask"]

        print(f"  [{idx+1}/{len(df_eval)}] Inferring {subject}...")
        try:
            image_tensor, t1w_01 = preprocess_volume(t1w_path)
            prob_map = infer_one_sample(model, image_tensor, patch_size, overlap, device, use_amp=True, use_tta=True)

            gt_vol = np.load(mask_path).astype(np.float32)
            # Pad mask to 188 slices along Z to align with T1w volume
            S = gt_vol.shape[0]
            if S < 188:
                gt_vol = np.pad(gt_vol, ((0, 188 - S), (0, 0), (0, 0)), mode="constant", constant_values=0.0)
            elif S > 188:
                gt_vol = gt_vol[:188]

            gt_vol = (gt_vol > 0).astype(np.float32)

            for threshold in thresholds:
                metrics = evaluate_sample_at_threshold(prob_map, gt_vol, threshold, min_cc_size)
                metrics["sample"] = subject
                results.append(metrics)

                # Generate slice visualization for the default 0.5 threshold
                if not args.no_slice_vis and abs(threshold - 0.5) < 0.01:
                    pred_bin = (prob_map > 0.5).astype(np.uint8)
                    pred_bin = remove_small_components(pred_bin, min_size=min_cc_size)
                    plot_slice_inference(subject, t1w_01, prob_map, pred_bin, gt_vol, 0.5, metrics, vis_dir)

        except Exception as e:
            print(f"    [ERROR] Failed on {subject}: {e}")
            traceback.print_exc()

    if not results:
        print("  ⚠️  No inference results collected!")
        return

    results_df = pd.DataFrame(results)
    results_csv = out_dir / f"results_{args.split}.csv"
    results_df.to_csv(str(results_csv), index=False)
    print(f"  Saved per-sample evaluation to: {results_csv}")

    # Calculate threshold aggregates
    agg_table = []
    best_mean_dice = -1.0
    best_threshold = 0.5

    for t in thresholds:
        t_df = results_df[results_df["threshold"] == t]
        mean_dice = float(t_df["dice"].mean())
        mean_det = float(t_df["detection_rate"].mean())
        mean_fp = float(t_df["n_false_pos"].mean())

        agg_table.append({
            "threshold": t,
            "mean_dice": round(mean_dice, 4),
            "mean_detection": round(mean_det, 4),
            "mean_false_positives": round(mean_fp, 4),
        })

        if mean_dice > best_mean_dice:
            best_mean_dice = mean_dice
            best_threshold = t

    summary = {
        "best_mean_dice": best_mean_dice,
        "best_threshold": best_threshold,
        "threshold_table": agg_table,
    }

    summary_json = out_dir / "inference_summary.json"
    with open(str(summary_json), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved inference summary to: {summary_json}")

    # Plot metrics
    plot_threshold_sweep(results_df, size_tau, out_dir)
    history_csv = Path(args.model_dir) / "history.csv"
    plot_training_curves(str(history_csv), Path(args.model_dir))

    print(f"  Inference and visualization completed successfully for split='{args.split}'")


if __name__ == "__main__":
    main()

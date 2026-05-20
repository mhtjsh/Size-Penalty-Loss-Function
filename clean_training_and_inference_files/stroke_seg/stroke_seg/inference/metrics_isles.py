"""
infer_stroke_cont_sizepen.py
=============================
Post-training inference and evaluation for the continuous size-penalty model (v5).
Spawned automatically by train_stroke_cont_sizepen.py after training completes.
Can also be run standalone.

v5 changes vs sweep (v4):
  ✓ --size_threshold REMOVED — replaced by --size_tau (float, default 600.0)
  ✓ No model sweep — single model, trained with exp(-V_g / τ_s) weighting
  ✓ Inference still sweeps over probability thresholds [0.3–0.7] to find the
    best operating point; this is NOT a training-time threshold, just post-hoc
    binarisation search
  ✓ Checkpoint stores 'size_tau' key (not 'size_threshold')
  ✓ Training curves extended: val_score, ema_val_score, val_missed_rate, all
    loss components (dice / blob / size) for both train and val splits

══════════════════════════════════════════════════════════════════════
CAUSAL MASK ANALYSIS — Failure Detection
══════════════════════════════════════════════════════════════════════
The mismatch channel (ch2) encodes the causal stroke signature:
  mismatch(x) = DWI(x) × (1 − clip(ADC(x), 0, 1))

During inference, we analyse the mismatch signal WITHIN predicted lesion
regions to flag potential failure modes:

  HIGH mismatch + missed GT    → False Negative (high causal signal, model missed it)
  LOW mismatch + positive pred → Suspicious False Positive (weak causal evidence)
  HIGH mismatch + correct pred → True Positive, high causal confidence
  LOW mismatch + correct neg   → True Negative, low causal signal (expected)

This analysis is saved in causal_analysis.csv and is useful for:
  1. Identifying failure cases for re-training
  2. Flagging predictions that lack causal support (potential FPs)
  3. Understanding which thresholds trade off recall vs precision

══════════════════════════════════════════════════════════════════════
SLICE VISUALISATIONS
══════════════════════════════════════════════════════════════════════
Two types of per-sample PNG grids are saved to inference/slice_vis/:

  1. {name}_slices_tau{τ}.png  — 7-column grid (one row per active slice):
       ADC | DWI | Mismatch | Prob-map | Pred | GT | DWI+Overlay

  2. {name}_causal_slices.png  — 6-column causal breakdown grid:
       DWI | GT | Pred | Mismatch | Causal-overlay (TP/FP/FN) | Signal bar

  Slices are selected by finding all axial planes that contain either
  GT or predicted voxels, then sub-sampling to at most MAX_VIS_SLICES.

  Use --no_slice_vis to skip generation (faster, less disk usage).

══════════════════════════════════════════════════════════════════════
Usage (standalone):
══════════════════════════════════════════════════════════════════════
  CUDA_VISIBLE_DEVICES=2 python3 infer_stroke_cont_sizepen.py --model_dir /path/to/log_cont_lossfxn/cont_sizepen_v5/model1 --split_csv /path/to/log_cont_lossfxn/cont_sizepen_v5/model1/split_info.csv --size_tau 600.0 --split test --gpu_id 2

  # Evaluate on validation set
  CUDA_VISIBLE_DEVICES=2 python3 infer_stroke_cont_sizepen.py --model_dir ... --split_csv ... --split val --gpu_id 2

  # Skip slice visualisations (faster)
  CUDA_VISIBLE_DEVICES=2 python3 infer_stroke_cont_sizepen.py --model_dir ... --split_csv ... --no_slice_vis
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
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import label as scipy_label

from stroke_seg.data.volume_io import load_volume_dhw

# ── GPU must be set BEFORE any CUDA call ──────────────────────────────────
def _setup_gpu(gpu_id_str: str):
    """Set CUDA_VISIBLE_DEVICES before any CUDA initialisation."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id_str
    print(f"  Inference GPU → physical GPU {gpu_id_str} "
          f"(mapped to cuda:0 inside this process)")


# Import model from training script (same directory)
_SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(_SCRIPT_DIR))

TARGET_SHAPE_DHW = (72, 112, 112)
CROP_EXTRA_SLICES_FROM = "end"


# ══════════════════════════════════════════════════════════════════════
# SECTION 1: PREPROCESSING — identical pipeline to training
# ══════════════════════════════════════════════════════════════════════

def normalize_to_unit(vol: np.ndarray, lo_pct: int = 1, hi_pct: int = 99) -> np.ndarray:
    """Percentile clip + scale to [0, 1]. Must match training exactly."""
    lo = np.percentile(vol, lo_pct)
    hi = np.percentile(vol, hi_pct)
    vol = np.clip(vol, lo, hi)
    return (vol - lo) / (hi - lo + 1e-8)


def compute_mismatch(adc_01: np.ndarray, dwi_01: np.ndarray) -> np.ndarray:
    """
    Causal stroke signature channel.
    Inputs must ALREADY be normalised to [0, 1].

    mismatch(x) = DWI(x) × (1 − clip(ADC(x), 0, 1))

    Values:
      Acute ischaemia  (DWI↑, ADC↓) → mismatch → 1.0   TRUE signal
      Normal tissue    (moderate)    → mismatch → moderate
      T2 shine-through (DWI↑, ADC=) → mismatch → ≈0    FP suppressed
      Chronic infarct  (DWI↓, ADC↑) → mismatch → 0     not flagged
    """
    m = dwi_01 * (1.0 - np.clip(adc_01, 0.0, 1.0))
    return np.clip(m, 0.0, 1.0).astype(np.float32)


def preprocess_volume(adc_path: str, dwi_path: str,
                      lo_pct: int = 1, hi_pct: int = 99):
    """
    Load and preprocess one sample for inference.
    Returns:
      image_tensor : (1, 3, D, H, W) float32  [ADC | DWI | Mismatch]
      adc_01       : (D, H, W) numpy  — for causal analysis
      dwi_01       : (D, H, W) numpy  — for causal analysis
      mismatch     : (D, H, W) numpy  — for causal analysis
    """
    adc_raw = load_volume_dhw(
        adc_path,
        target_shape=TARGET_SHAPE_DHW,
        crop_from=CROP_EXTRA_SLICES_FROM,
    )
    dwi_raw = load_volume_dhw(
        dwi_path,
        target_shape=TARGET_SHAPE_DHW,
        crop_from=CROP_EXTRA_SLICES_FROM,
    )

    adc_01   = normalize_to_unit(adc_raw, lo_pct, hi_pct)
    dwi_01   = normalize_to_unit(dwi_raw, lo_pct, hi_pct)
    mismatch = compute_mismatch(adc_01, dwi_01)

    image        = np.stack([adc_01, dwi_01, mismatch], axis=0)   # (3, D, H, W)
    image_tensor = torch.from_numpy(image).unsqueeze(0)            # (1, 3, D, H, W)
    return image_tensor, adc_01, dwi_01, mismatch


# ══════════════════════════════════════════════════════════════════════
# SECTION 2: MODEL LOADING
# ══════════════════════════════════════════════════════════════════════

def load_model_from_checkpoint(model_dir: str, device: torch.device):
    """
    Load best_model.pth from model_dir.
    Reads in_channels, base_filters, dropout, size_tau from checkpoint
    metadata to reconstruct the architecture — no config import needed.

    v5 change: checkpoint stores 'size_tau' (float) instead of 'size_threshold' (int).
    """
    ckpt_path = str(Path(model_dir) / "best_model.pth")
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"No checkpoint found at: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    in_ch    = ckpt.get("in_channels",  3)
    filters  = ckpt.get("base_filters", 32)
    dropout  = ckpt.get("dropout",      0.20)
    size_tau = ckpt.get("size_tau",     600.0)   # v5 key — no size_threshold
    ep       = ckpt.get("epoch",        "?")
    vd       = ckpt.get("val_dice",     None)
    vs       = ckpt.get("val_score",    None)
    vm       = ckpt.get("val_missed_rate", None)

    # Late import to avoid circular dependency
    from stroke_seg.models.attention_unet3d import AttentionUNet3D
    model = AttentionUNet3D(in_channels=in_ch, num_classes=1,
                             base_filters=filters, dropout=dropout)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    print(f"  ✅ Loaded checkpoint: {ckpt_path}")
    print(f"     epoch={ep}  "
          f"val_dice={f'{vd:.4f}' if vd is not None else '?'}  "
          f"val_score={f'{vs:.4f}' if vs is not None else '?'}  "
          f"val_missed={f'{vm:.3f}' if vm is not None else '?'}")
    print(f"     in_ch={in_ch}  filters={filters}  dropout={dropout}  "
          f"size_tau={size_tau}")
    return model, size_tau


# ══════════════════════════════════════════════════════════════════════
# SECTION 3: SLIDING WINDOW INFERENCE + 8-FLIP TTA
# ══════════════════════════════════════════════════════════════════════

def _gauss_weight(size, sigma=0.4):
    axes  = [np.linspace(-1, 1, s) for s in size]
    grids = np.meshgrid(*axes, indexing="ij")
    w     = np.exp(-0.5 * sum(g**2 for g in grids) / sigma**2)
    return np.clip(w, w.max() * 0.01, None).astype(np.float32)


@torch.no_grad()
def sliding_window_inference(model, image_tensor, patch_size,
                               overlap=0.75, device="cuda", use_amp=True):
    """Gaussian-weighted sliding window. Returns (1, 1, D, H, W) prob map."""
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

    for sd in starts(D, pd, stride_d):
        for sh in starts(H, ph, stride_h):
            for sw in starts(W, pw, stride_w):
                patch = image_tensor[:, :, sd:sd+pd, sh:sh+ph, sw:sw+pw]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    _, p = model(patch)
                pred_acc [:, :, sd:sd+pd, sh:sh+ph, sw:sw+pw] += p * weight
                count_acc[:, :, sd:sd+pd, sh:sh+ph, sw:sw+pw] += weight

    return pred_acc / (count_acc + 1e-8)


@torch.no_grad()
def sliding_window_tta(model, image_tensor, patch_size,
                        overlap=0.75, device="cuda", use_amp=True):
    """8-flip TTA. Returns averaged (1, 1, D, H, W) prob map."""
    axes_list = [[], [2], [3], [4], [2, 3], [2, 4], [3, 4], [2, 3, 4]]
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


def remove_small_components(pred_np: np.ndarray, min_size: int = 5) -> np.ndarray:
    """Remove connected components smaller than min_size from binary array."""
    if pred_np.sum() == 0:
        return pred_np
    labelled, n = scipy_label(pred_np)
    out = np.zeros_like(pred_np)
    for cid in range(1, n + 1):
        if (labelled == cid).sum() >= min_size:
            out[labelled == cid] = 1
    return out


def infer_one_sample(model, image_tensor, patch_size,
                      overlap, device, use_amp, use_tta):
    """Run inference on a single (1, 3, D, H, W) tensor. Returns prob map numpy."""
    image_tensor = image_tensor.to(device)
    if use_tta:
        prob_map = sliding_window_tta(
            model, image_tensor, patch_size,
            overlap=overlap, device=str(device), use_amp=use_amp)
    else:
        prob_map = sliding_window_inference(
            model, image_tensor, patch_size,
            overlap=overlap, device=str(device), use_amp=use_amp)
    return prob_map[0, 0].cpu().numpy()   # (D, H, W)


# ══════════════════════════════════════════════════════════════════════
# SECTION 4: METRICS
# ══════════════════════════════════════════════════════════════════════

def compute_dice(pred_bin: np.ndarray, gt_bin: np.ndarray,
                  smooth: float = 1e-5) -> float:
    inter = (pred_bin * gt_bin).sum()
    union = pred_bin.sum() + gt_bin.sum()
    return float((2.0 * inter + smooth) / (union + smooth))


def compute_lesion_detection(pred_bin: np.ndarray, gt_bin: np.ndarray,
                               min_overlap: int = 1) -> dict:
    """
    Instance-level detection metrics.
    A GT lesion is "detected" if ≥ min_overlap predicted voxel falls inside it.
    A predicted lesion is a "false positive" if it has 0 overlap with GT.
    """
    gt_lab,   n_gt   = scipy_label(gt_bin.astype(np.uint8))
    pred_lab, n_pred = scipy_label(pred_bin.astype(np.uint8))

    detected  = 0
    for cid in range(1, n_gt + 1):
        if (pred_bin[gt_lab == cid] > 0).sum() >= min_overlap:
            detected += 1

    false_pos = 0
    for cid in range(1, n_pred + 1):
        if (gt_bin[pred_lab == cid] > 0).sum() == 0:
            false_pos += 1

    return {
        "n_gt_lesions":   n_gt,
        "n_detected":     detected,
        "n_missed":       n_gt - detected,
        "detection_rate": detected / max(n_gt, 1),
        "n_pred_lesions": n_pred,
        "n_false_pos":    false_pos,
    }


def compute_volume_ml(binary: np.ndarray,
                       voxel_vol_ml: float = 0.00484) -> float:
    """Volume in mL. Default: 0.8984×0.8984×6.0 mm³ ≈ 4.84 mm³ = 0.00484 mL."""
    return float(binary.sum()) * voxel_vol_ml


# ══════════════════════════════════════════════════════════════════════
# SECTION 5: CAUSAL MASK ANALYSIS — Failure Detection
# ══════════════════════════════════════════════════════════════════════

def analyse_causal_signal(pred_bin: np.ndarray,
                            gt_bin:   np.ndarray,
                            mismatch: np.ndarray) -> dict:
    """
    Characterise prediction quality using the causal stroke signature.

    Returns a dict with the following causal diagnostics:

    mismatch_in_pred_mean:
      Mean mismatch value inside the predicted lesion region.
      LOW (<0.15) → prediction has weak causal support → suspicious FP
      HIGH (>0.40) → prediction is causally supported → likely correct

    mismatch_in_gt_mean:
      Mean mismatch value inside the GT lesion.
      Always HIGH for acute strokes. LOW → subacute/chronic or atypical.

    mismatch_in_missed_mean:
      Mean mismatch in missed GT regions (GT=1, pred=0).
      HIGH mismatch in missed region → strong causal signal the model missed
        → HIGH PRIORITY failure case
      LOW mismatch → lesion has weak causal signal, atypical case.

    causal_confidence:
      Qualitative label: HIGH / MEDIUM / LOW / FP_RISK / NO_PRED / NO_GT
    """
    result = {}

    in_pred = pred_bin.astype(bool)
    result["mismatch_in_pred_mean"] = float(mismatch[in_pred].mean()) if in_pred.any() else 0.0
    result["mismatch_in_pred_std"]  = float(mismatch[in_pred].std())  if in_pred.any() else 0.0

    in_gt = gt_bin.astype(bool)
    result["mismatch_in_gt_mean"]   = float(mismatch[in_gt].mean())   if in_gt.any() else 0.0
    result["mismatch_in_gt_std"]    = float(mismatch[in_gt].std())    if in_gt.any() else 0.0

    missed = in_gt & ~in_pred
    result["mismatch_in_missed_mean"] = float(mismatch[missed].mean()) if missed.any() else 0.0
    result["n_missed_vox"]            = int(missed.sum())

    false_pos = in_pred & ~in_gt
    result["mismatch_in_fp_mean"] = float(mismatch[false_pos].mean()) if false_pos.any() else 0.0
    result["n_fp_vox"]            = int(false_pos.sum())

    # ── Causal confidence label ──────────────────────────────────────
    m_pred = result["mismatch_in_pred_mean"]
    m_fp   = result["mismatch_in_fp_mean"]
    m_miss = result["mismatch_in_missed_mean"]

    if not in_pred.any():
        label = "NO_PRED"
    elif not in_gt.any():
        label = "NO_GT"
    elif m_pred >= 0.40:
        label = "HIGH"
    elif m_pred >= 0.20:
        label = "MEDIUM"
    elif m_fp > 0.10:
        label = "FP_RISK"
    else:
        label = "LOW"

    result["high_priority_miss"] = (m_miss > 0.35 and result["n_missed_vox"] > 50)
    result["causal_confidence"]  = label
    return result


# ══════════════════════════════════════════════════════════════════════
# SECTION 6: PER-SAMPLE INFERENCE AND EVALUATION
# ══════════════════════════════════════════════════════════════════════

def evaluate_sample_at_threshold(prob_map:  np.ndarray,
                                   gt_np:    np.ndarray,
                                   mismatch: np.ndarray,
                                   threshold: float,
                                   min_cc_size: int,
                                   voxel_vol_ml: float = 0.00484) -> dict:
    """
    Threshold prob_map → binary, remove small components, compute all metrics.
    Returns a flat dict suitable for CSV logging.
    """
    pred_raw  = (prob_map > threshold).astype(np.uint8)
    pred_filt = remove_small_components(pred_raw, min_size=min_cc_size)

    dice     = compute_dice(pred_filt, gt_np)
    det      = compute_lesion_detection(pred_filt, gt_np)
    pred_vol = compute_volume_ml(pred_filt, voxel_vol_ml)
    gt_vol   = compute_volume_ml(gt_np,     voxel_vol_ml)
    causal   = analyse_causal_signal(pred_filt, gt_np, mismatch)

    pred_mask_bool = pred_filt.astype(bool)
    mean_conf = float(prob_map[pred_mask_bool].mean()) if pred_mask_bool.any() else 0.0

    return {
        "threshold":            threshold,
        "dice":                 round(dice, 4),
        "detection_rate":       round(det["detection_rate"], 4),
        "n_gt_lesions":         det["n_gt_lesions"],
        "n_detected":           det["n_detected"],
        "n_missed":             det["n_missed"],
        "n_pred_lesions":       det["n_pred_lesions"],
        "n_false_pos":          det["n_false_pos"],
        "gt_vol_ml":            round(gt_vol,   3),
        "pred_vol_ml":          round(pred_vol, 3),
        "mean_pred_confidence": round(mean_conf, 4),
        **{f"causal_{k}": v for k, v in causal.items()},
    }


# ══════════════════════════════════════════════════════════════════════
# SECTION 7a: PLOTTING — training curves (v5 extended history)
# ══════════════════════════════════════════════════════════════════════

def plot_training_curves(history_csv: str, out_dir: Path):
    """
    Load history.csv and plot:
      Row 0: train/val total loss  |  train/val dice
      Row 1: train loss components |  val loss components
      Row 2: val_score / ema_val_score  |  val_missed_rate
      Row 3: learning rate (full width)

    v5 history.csv adds: val_missed_rate, val_score, ema_val_score,
    train/val _dice_comp, _blob_comp, _size_comp.
    """
    if not Path(history_csv).exists():
        print(f"  ⚠️  history.csv not found: {history_csv}")
        return
    try:
        df     = pd.read_csv(history_csv)
        epochs = range(1, len(df) + 1)

        # ── 3×2 grid + 1 full-width LR row ──────────────────────────────
        fig = plt.figure(figsize=(16, 18))
        gs  = fig.add_gridspec(4, 2, hspace=0.45, wspace=0.32)

        # ── Row 0: total loss + dice ─────────────────────────────────────
        ax = fig.add_subplot(gs[0, 0])
        ax.plot(epochs, df["train_loss"], label="train", linewidth=1.5)
        ax.plot(epochs, df["val_loss"],   label="val",   linewidth=1.5)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Total Loss")
        ax.set_title("Total Loss (Dice×1.0 + Blob×0.5 + Size×0.2)")
        ax.legend(); ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[0, 1])
        ax.plot(epochs, df["train_dice"], label="train", linewidth=1.5)
        ax.plot(epochs, df["val_dice"],   label="val",   linewidth=1.5)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Dice")
        ax.set_title("Dice Score"); ax.legend(); ax.grid(alpha=0.3)

        # ── Row 1: loss components (train and val separately) ────────────
        ax = fig.add_subplot(gs[1, 0])
        for col, lbl, c in [("train_dice_comp", "dice", "#1f77b4"),
                              ("train_blob_comp", "blob", "#ff7f0e"),
                              ("train_size_comp", "size", "#2ca02c")]:
            if col in df.columns:
                ax.plot(epochs, df[col], label=lbl, linewidth=1.2, color=c)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss Component (unweighted)")
        ax.set_title("Train Loss Components")
        ax.legend(); ax.grid(alpha=0.3)

        ax = fig.add_subplot(gs[1, 1])
        for col, lbl, c in [("val_dice_comp", "dice", "#1f77b4"),
                              ("val_blob_comp", "blob", "#ff7f0e"),
                              ("val_size_comp", "size", "#2ca02c")]:
            if col in df.columns:
                ax.plot(epochs, df[col], label=lbl, linewidth=1.2, color=c)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss Component (unweighted)")
        ax.set_title("Val Loss Components")
        ax.legend(); ax.grid(alpha=0.3)

        # ── Row 2: composite val score (raw + EMA) + missed rate ─────────
        ax = fig.add_subplot(gs[2, 0])
        if "val_score" in df.columns:
            ax.plot(epochs, df["val_score"],     label="val_score (raw)",
                    linewidth=1.2, alpha=0.5)
        if "ema_val_score" in df.columns:
            ax.plot(epochs, df["ema_val_score"], label="ema_val_score",
                    linewidth=2.0, color="#d62728")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Score  (Dice − 0.3 × missed_rate)")
        ax.set_title("Composite Val Score\n"
                     "  raw=Dice−0.3×missed  |  EMA=model selection criterion")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        # Mark best EMA epoch
        if "ema_val_score" in df.columns:
            best_ep = int(df["ema_val_score"].idxmax()) + 1
            ax.axvline(best_ep, color="#d62728", linestyle="--",
                       alpha=0.6, label=f"best ep={best_ep}")

        ax = fig.add_subplot(gs[2, 1])
        if "val_missed_rate" in df.columns:
            ax.plot(epochs, df["val_missed_rate"],
                    color="#9467bd", linewidth=1.5, label="missed_rate")
            ax.set_xlabel("Epoch"); ax.set_ylabel("Missed Lesion Rate")
            ax.set_title("Val Missed Lesion Rate\n"
                         "  (GT CC detected if ≥10% overlap with prediction)")
            ax.legend(fontsize=8); ax.grid(alpha=0.3)
            ax.set_ylim(0, None)

        # ── Row 3: learning rate (full width) ────────────────────────────
        ax = fig.add_subplot(gs[3, :])
        if "lr" in df.columns:
            ax.semilogy(epochs, df["lr"], linewidth=1.5, color="#8c564b")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Learning Rate (log)")
        ax.set_title("OneCycleLR Schedule"); ax.grid(alpha=0.3)

        fig.suptitle("Training Curves — v5 Continuous Size Penalty Model",
                     fontsize=13, y=0.995)

        fig_path = out_dir / "training_curves.png"
        fig.savefig(str(fig_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  📈 Training curves → {fig_path}")
    except Exception as e:
        print(f"  ⚠️  Could not plot training curves: {e}")
        traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════
# SECTION 7b: PLOTTING — threshold sweep summary (post-hoc binarisation)
# ══════════════════════════════════════════════════════════════════════

def plot_threshold_sweep(results_df: pd.DataFrame,
                          size_tau: float,
                          out_dir: Path):
    """
    Per-threshold summary plots for the single v5 model.
    x-axis: probability threshold τ (post-hoc binarisation, NOT a training param)
    """
    try:
        thresholds = sorted(results_df["threshold"].unique())
        metrics    = ["dice", "detection_rate", "n_false_pos", "gt_vol_ml"]
        titles     = [
            "Mean Dice",
            "Mean Detection Rate",
            "Mean False Positives",
            "GT Volume (mL) — distribution check",
        ]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(
            f"v5 Continuous Size Penalty (τ_s={size_tau:.0f}) "
            f"— Post-hoc Threshold Sweep",
            fontsize=13,
        )

        for ax, metric, title in zip(axes.flat, metrics, titles):
            means = [results_df[results_df["threshold"] == t][metric].mean()
                     for t in thresholds]
            stds  = [results_df[results_df["threshold"] == t][metric].std()
                     for t in thresholds]
            ax.errorbar(thresholds, means, yerr=stds, marker="o",
                        capsize=4, linewidth=1.8)
            ax.set_xlabel("Binarisation threshold τ")
            ax.set_ylabel(metric)
            ax.set_title(title)
            ax.set_xticks(thresholds)
            ax.grid(alpha=0.3)

            best_idx = int(
                np.argmax(means) if metric in ("dice", "detection_rate")
                else np.argmin(means)
            )
            ax.axvline(thresholds[best_idx], color="red",
                       linestyle="--", alpha=0.5,
                       label=f"best τ={thresholds[best_idx]}")
            ax.legend(fontsize=8)

        plt.tight_layout()
        fig_path = out_dir / "threshold_sweep.png"
        fig.savefig(str(fig_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  📊 Threshold sweep plot → {fig_path}")
    except Exception as e:
        print(f"  ⚠️  Could not plot threshold sweep: {e}")


# ══════════════════════════════════════════════════════════════════════
# SECTION 7c: PLOTTING — causal analysis
# ══════════════════════════════════════════════════════════════════════

def plot_causal_analysis(causal_df: pd.DataFrame,
                          size_tau: float,
                          out_dir: Path):
    """
    Scatter plot: Dice vs mismatch_in_pred_mean, coloured by causal_confidence.
    Right panel: distribution of mismatch signal in missed regions per threshold.
    """
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(
            f"Causal Mask Analysis — v5 Continuous Size Penalty (τ_s={size_tau:.0f})",
            fontsize=13,
        )

        colours = {
            "HIGH":    "#2ca02c",
            "MEDIUM":  "#ff7f0e",
            "LOW":     "#d62728",
            "FP_RISK": "#9467bd",
            "NO_PRED": "#7f7f7f",
            "NO_GT":   "#bcbd22",
        }

        # Left: Dice vs causal mismatch signal in prediction
        ax = axes[0]
        for conf, grp in causal_df.groupby("causal_causal_confidence",
                                             observed=True):
            c = colours.get(conf, "#aec7e8")
            ax.scatter(grp["causal_mismatch_in_pred_mean"], grp["dice"],
                       c=c, label=conf, alpha=0.7, s=30, edgecolors="none")

        hp_miss = causal_df[causal_df.get("causal_high_priority_miss",
                                           pd.Series(dtype=bool)) == True]
        if len(hp_miss) > 0:
            ax.scatter(hp_miss["causal_mismatch_in_pred_mean"], hp_miss["dice"],
                       facecolors="none", edgecolors="black", s=80,
                       linewidths=1.5, label="⚠ high-priority miss", zorder=5)

        ax.set_xlabel("Mismatch Signal in Predicted Region")
        ax.set_ylabel("Dice Score")
        ax.set_title("Dice vs Causal Signal in Prediction")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)
        ax.set_xlim(-0.05, 1.05)

        # Right: missed mismatch signal distribution across thresholds
        ax = axes[1]
        for t in sorted(causal_df["threshold"].unique()):
            grp = causal_df[causal_df["threshold"] == t]
            ax.hist(grp["causal_mismatch_in_missed_mean"],
                    bins=20, alpha=0.5, label=f"τ={t}", density=True)
        ax.set_xlabel("Mismatch Signal in Missed GT Regions")
        ax.set_ylabel("Density")
        ax.set_title("Causal Signal in Missed Regions\n"
                     "(high = model missed causally-supported lesion)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

        plt.tight_layout()
        fig_path = out_dir / "causal_analysis.png"
        fig.savefig(str(fig_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  🔬 Causal analysis plot → {fig_path}")
    except Exception as e:
        print(f"  ⚠️  Could not plot causal analysis: {e}")


# ══════════════════════════════════════════════════════════════════════
# SECTION 7d: SLICE-BY-SLICE VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════

# Maximum axial slices rendered per sample (sub-sampled evenly).
MAX_VIS_SLICES = 12


def _select_active_slices(gt_np: np.ndarray,
                           pred_bin: np.ndarray,
                           max_slices: int = MAX_VIS_SLICES) -> list:
    """
    Return axial slice indices (axis-0) containing foreground in GT or pred.
    Falls back to centre slices for empty predictions.
    """
    active = [z for z in range(gt_np.shape[0])
              if gt_np[z].any() or pred_bin[z].any()]
    if not active:
        D      = gt_np.shape[0]
        active = list(range(D // 4, 3 * D // 4))
    if len(active) <= max_slices:
        return active
    idx = np.round(np.linspace(0, len(active) - 1, max_slices)).astype(int)
    return [active[i] for i in idx]


def plot_slice_inference(name: str,
                          adc_01:   np.ndarray,
                          dwi_01:   np.ndarray,
                          mismatch: np.ndarray,
                          prob_map: np.ndarray,
                          pred_bin: np.ndarray,
                          gt_np:    np.ndarray,
                          threshold: float,
                          metrics:  dict,
                          out_dir:  Path) -> None:
    """
    Save a 7-column × N-row axial slice grid for one sample at one threshold.

    Columns per slice
    -----------------
    0  ADC           — greyscale
    1  DWI           — greyscale
    2  Mismatch      — hot colormap  (causal channel)
    3  Prob-map      — plasma colormap, 0→1 range
    4  Prediction    — binary, red on black
    5  GT mask       — binary, green on black
    6  DWI + overlay — DWI background, GT contour green, pred contour red
    """
    try:
        slices    = _select_active_slices(gt_np, pred_bin)
        n_rows    = len(slices)
        n_cols    = 7
        col_labels = ["ADC", "DWI", "Mismatch\n(causal)", "Prob-map",
                       f"Pred (τ={threshold})", "GT", "DWI + Overlay"]

        fig_h = max(2.0 * n_rows, 4)
        fig_w = 2.4 * n_cols
        fig, axes = plt.subplots(n_rows, n_cols,
                                  figsize=(fig_w, fig_h),
                                  squeeze=False)

        dice   = metrics.get("dice",                      float("nan"))
        conf   = metrics.get("causal_causal_confidence",  "?")
        pv     = metrics.get("pred_vol_ml",               0.0)
        gv     = metrics.get("gt_vol_ml",                 0.0)
        hp     = metrics.get("causal_high_priority_miss", False)
        hp_tag = "  ⚠ HIGH-PRIORITY MISS" if hp else ""

        fig.suptitle(
            f"{name}  |  τ={threshold}  |  Dice={dice:.4f}  |  "
            f"GT={gv:.2f} mL  Pred={pv:.2f} mL  |  Causal={conf}{hp_tag}",
            fontsize=9, y=1.01,
        )

        for c, lbl in enumerate(col_labels):
            axes[0, c].set_title(lbl, fontsize=7, pad=2)

        for row_idx, z in enumerate(slices):
            adc_s  = adc_01[z]
            dwi_s  = dwi_01[z]
            mm_s   = mismatch[z]
            prob_s = prob_map[z]
            pred_s = pred_bin[z]
            gt_s   = gt_np[z]

            def _show(ax, img, cmap, vmin=0, vmax=1):
                ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax,
                          interpolation="nearest", aspect="equal")
                ax.set_xticks([]); ax.set_yticks([])

            _show(axes[row_idx, 0], adc_s,  "gray")
            _show(axes[row_idx, 1], dwi_s,  "gray")
            _show(axes[row_idx, 2], mm_s,   "hot")
            _show(axes[row_idx, 3], prob_s, "plasma")

            # Prediction: red voxels on black
            pred_rgba = np.zeros((*pred_s.shape, 4), dtype=np.float32)
            pred_rgba[pred_s == 1] = [1.0, 0.2, 0.2, 1.0]
            axes[row_idx, 4].imshow(np.zeros_like(pred_s), cmap="gray",
                                     vmin=0, vmax=1, aspect="equal")
            axes[row_idx, 4].imshow(pred_rgba, interpolation="nearest",
                                     aspect="equal")
            axes[row_idx, 4].set_xticks([]); axes[row_idx, 4].set_yticks([])

            # GT: green voxels on black
            gt_rgba = np.zeros((*gt_s.shape, 4), dtype=np.float32)
            gt_rgba[gt_s == 1] = [0.2, 1.0, 0.2, 1.0]
            axes[row_idx, 5].imshow(np.zeros_like(gt_s), cmap="gray",
                                     vmin=0, vmax=1, aspect="equal")
            axes[row_idx, 5].imshow(gt_rgba, interpolation="nearest",
                                     aspect="equal")
            axes[row_idx, 5].set_xticks([]); axes[row_idx, 5].set_yticks([])

            # Overlay: DWI background + GT contour (green) + pred contour (red)
            ax_ov = axes[row_idx, 6]
            ax_ov.imshow(dwi_s, cmap="gray", vmin=0, vmax=1,
                          interpolation="nearest", aspect="equal")
            if gt_s.any():
                ax_ov.contour(gt_s, levels=[0.5],
                               colors=["#00ff00"], linewidths=0.8)
            if pred_s.any():
                ax_ov.contour(pred_s, levels=[0.5],
                               colors=["#ff4444"], linewidths=0.8)
            ax_ov.set_xticks([]); ax_ov.set_yticks([])

            axes[row_idx, 0].set_ylabel(f"z={z}", fontsize=6, rotation=0,
                                         labelpad=18, va="center")

        handles = [
            mpatches.Patch(color="#00ff00", label="GT"),
            mpatches.Patch(color="#ff4444", label="Pred"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=2,
                   fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))

        plt.tight_layout(rect=[0, 0.02, 1, 1])
        tau_str  = str(threshold).replace(".", "")
        fig_path = out_dir / f"{name}_slices_tau{tau_str}.png"
        fig.savefig(str(fig_path), dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"    🖼  Slice grid  → {fig_path.name}")
    except Exception as e:
        print(f"  ⚠️  Could not plot slice inference for {name}: {e}")
        traceback.print_exc()


def plot_causal_mask_slices(name: str,
                             dwi_01:   np.ndarray,
                             mismatch: np.ndarray,
                             prob_map: np.ndarray,
                             pred_bin: np.ndarray,
                             gt_np:    np.ndarray,
                             threshold: float,
                             causal_metrics: dict,
                             out_dir:  Path) -> None:
    """
    Save a 6-column × N-row causal-mask breakdown grid for one sample.

    Columns per slice
    -----------------
    0  DWI                 — background reference
    1  GT mask             — green
    2  Prediction          — red (after CC filtering)
    3  Mismatch channel    — hot colormap
    4  Causal overlay      — TP green / FP red / FN yellow on DWI background
    5  Per-slice signal bar — mean mismatch in TP / FP / FN sub-regions
    """
    try:
        slices    = _select_active_slices(gt_np, pred_bin)
        n_rows    = len(slices)
        n_cols    = 6
        col_labels = ["DWI", "GT", f"Pred (τ={threshold})",
                       "Mismatch", "Causal Overlay\n(TP/FP/FN)", "Slice Signal"]

        fig_h = max(2.2 * n_rows, 4)
        fig_w = 2.4 * n_cols
        fig, axes = plt.subplots(n_rows, n_cols,
                                  figsize=(fig_w, fig_h),
                                  squeeze=False)

        conf   = causal_metrics.get("causal_confidence",          "?")
        m_pred = causal_metrics.get("mismatch_in_pred_mean",       0.0)
        m_miss = causal_metrics.get("mismatch_in_missed_mean",     0.0)
        m_fp   = causal_metrics.get("mismatch_in_fp_mean",         0.0)
        hp     = causal_metrics.get("high_priority_miss",          False)

        fig.suptitle(
            f"Causal Mask Slices — {name}  |  τ={threshold}  |  conf={conf}\n"
            f"mismatch: pred={m_pred:.3f}  missed={m_miss:.3f}  fp={m_fp:.3f}"
            + ("  ⚠ HIGH-PRIORITY MISS" if hp else ""),
            fontsize=8, y=1.02,
        )

        for c, lbl in enumerate(col_labels):
            axes[0, c].set_title(lbl, fontsize=7, pad=2)

        for row_idx, z in enumerate(slices):
            dwi_s  = dwi_01[z]
            mm_s   = mismatch[z]
            pred_s = pred_bin[z].astype(bool)
            gt_s   = gt_np[z].astype(bool)

            tp_s = pred_s & gt_s
            fp_s = pred_s & ~gt_s
            fn_s = ~pred_s & gt_s

            # 0 — DWI
            axes[row_idx, 0].imshow(dwi_s, cmap="gray", vmin=0, vmax=1,
                                     interpolation="nearest", aspect="equal")
            axes[row_idx, 0].set_xticks([]); axes[row_idx, 0].set_yticks([])
            axes[row_idx, 0].set_ylabel(f"z={z}", fontsize=6, rotation=0,
                                         labelpad=18, va="center")

            # 1 — GT mask
            gt_rgba = np.zeros((*gt_s.shape, 4), dtype=np.float32)
            gt_rgba[gt_s] = [0.2, 1.0, 0.2, 1.0]
            axes[row_idx, 1].imshow(np.zeros_like(dwi_s), cmap="gray",
                                     vmin=0, vmax=1, aspect="equal")
            axes[row_idx, 1].imshow(gt_rgba, interpolation="nearest",
                                     aspect="equal")
            axes[row_idx, 1].set_xticks([]); axes[row_idx, 1].set_yticks([])

            # 2 — Prediction
            pred_rgba = np.zeros((*pred_s.shape, 4), dtype=np.float32)
            pred_rgba[pred_s] = [1.0, 0.2, 0.2, 1.0]
            axes[row_idx, 2].imshow(np.zeros_like(dwi_s), cmap="gray",
                                     vmin=0, vmax=1, aspect="equal")
            axes[row_idx, 2].imshow(pred_rgba, interpolation="nearest",
                                     aspect="equal")
            axes[row_idx, 2].set_xticks([]); axes[row_idx, 2].set_yticks([])

            # 3 — Mismatch channel
            axes[row_idx, 3].imshow(mm_s, cmap="hot", vmin=0, vmax=1,
                                     interpolation="nearest", aspect="equal")
            axes[row_idx, 3].set_xticks([]); axes[row_idx, 3].set_yticks([])

            # 4 — Causal overlay: TP (green) / FP (red) / FN (yellow) on DWI
            ax_ov = axes[row_idx, 4]
            ax_ov.imshow(dwi_s, cmap="gray", vmin=0, vmax=1,
                          interpolation="nearest", aspect="equal")
            overlay = np.zeros((*dwi_s.shape, 4), dtype=np.float32)
            overlay[tp_s] = [0.0,  1.0,  0.0,  0.55]
            overlay[fp_s] = [1.0,  0.15, 0.15, 0.55]
            overlay[fn_s] = [1.0,  1.0,  0.0,  0.55]
            ax_ov.imshow(overlay, interpolation="nearest", aspect="equal")
            ax_ov.set_xticks([]); ax_ov.set_yticks([])

            # 5 — Per-slice signal bar (mean mismatch in TP / FP / FN)
            ax_bar = axes[row_idx, 5]
            mm_vals = {
                "TP": float(mm_s[tp_s].mean()) if tp_s.any() else 0.0,
                "FP": float(mm_s[fp_s].mean()) if fp_s.any() else 0.0,
                "FN": float(mm_s[fn_s].mean()) if fn_s.any() else 0.0,
            }
            bar_colours = {"TP": "#2ca02c", "FP": "#d62728", "FN": "#ffdd00"}
            labels_bar  = list(mm_vals.keys())
            values_bar  = [mm_vals[k] for k in labels_bar]
            colours_bar = [bar_colours[k] for k in labels_bar]
            bars = ax_bar.barh(labels_bar, values_bar,
                               color=colours_bar, height=0.5)
            ax_bar.set_xlim(0, 1)
            ax_bar.set_xlabel("mean mismatch", fontsize=5)
            ax_bar.tick_params(axis="both", labelsize=5)
            ax_bar.axvline(0.40, color="grey", linestyle="--",
                            linewidth=0.7, alpha=0.7)
            ax_bar.axvline(0.20, color="grey", linestyle=":",
                            linewidth=0.7, alpha=0.7)
            for bar, val in zip(bars, values_bar):
                ax_bar.text(min(val + 0.02, 0.95),
                             bar.get_y() + bar.get_height() / 2,
                             f"{val:.2f}", va="center", fontsize=5)

        legend_patches = [
            mpatches.Patch(color="#00ff00", alpha=0.6, label="TP"),
            mpatches.Patch(color="#ff2424", alpha=0.6, label="FP"),
            mpatches.Patch(color="#ffff00", alpha=0.6, label="FN (missed)"),
        ]
        fig.legend(handles=legend_patches, loc="lower center", ncol=3,
                   fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))

        plt.tight_layout(rect=[0, 0.02, 1, 1])
        fig_path = out_dir / f"{name}_causal_slices.png"
        fig.savefig(str(fig_path), dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"    🔬 Causal slices → {fig_path.name}")
    except Exception as e:
        print(f"  ⚠️  Could not plot causal mask slices for {name}: {e}")
        traceback.print_exc()


# ══════════════════════════════════════════════════════════════════════
# SECTION 8: MAIN INFERENCE LOOP
# ══════════════════════════════════════════════════════════════════════

def run_inference(args):
    # ── Device ────────────────────────────────────────────────────────
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"\n  Device : {props.name}  ({props.total_memory/1e9:.1f} GB)")
    else:
        print("\n  ⚠️  Running on CPU (no GPU available)")

    # ── Output directories ─────────────────────────────────────────────
    model_dir = Path(args.model_dir)
    infer_dir = model_dir / "inference"
    infer_dir.mkdir(parents=True, exist_ok=True)

    save_slices = not args.no_slice_vis
    if save_slices:
        slice_vis_dir = infer_dir / "slice_vis"
        slice_vis_dir.mkdir(parents=True, exist_ok=True)
        print(f"  🗂  Slice visualisations → {slice_vis_dir}")
    else:
        slice_vis_dir = None
        print("  ℹ️  Slice visualisations disabled (--no_slice_vis)")

    # ── Training curves (from history.csv) ────────────────────────────
    plot_training_curves(str(model_dir / "history.csv"), infer_dir)

    # ── Load model + read size_tau from checkpoint ────────────────────
    model, ckpt_size_tau = load_model_from_checkpoint(str(model_dir), device)

    # CLI arg overrides checkpoint value (e.g. for debugging)
    size_tau = args.size_tau if args.size_tau is not None else ckpt_size_tau
    print(f"  τ_s (size_tau) : {size_tau:.1f} vox  "
          f"[from {'--size_tau arg' if args.size_tau is not None else 'checkpoint'}]")

    # ── Inference settings — must match training ──────────────────────
    patch_size  = (32, 112, 112)
    overlap     = 0.75            # config.INFERENCE_OVERLAP
    use_tta     = not args.no_tta
    min_cc_size = 5               # config.MIN_CC_SIZE
    thresholds  = [0.3, 0.4, 0.5, 0.6, 0.7]  # config.INFERENCE_THRESHOLDS

    # ── Load split CSV ────────────────────────────────────────────────
    split_df = pd.read_csv(args.split_csv)
    if "split" in split_df.columns and args.split != "all":
        eval_df = split_df[split_df["split"] == args.split].reset_index(drop=True)
    else:
        eval_df = split_df.reset_index(drop=True)

    print(f"\n  Evaluating {len(eval_df)} samples (split='{args.split}') ...")
    print(f"  Thresholds (post-hoc binarisation) : {thresholds}")
    print(f"  TTA        : {use_tta}  |  MinCC : {min_cc_size}  |  "
          f"Overlap : {overlap}\n")

    # ── Per-sample, per-threshold results ─────────────────────────────
    all_rows = []

    for i, row in eval_df.iterrows():
        adc_path  = row["adc"]
        dwi_path  = row["dwi"]
        mask_path = row["mask"]
        name      = Path(adc_path).stem.replace("_adc", "")

        try:
            # Preprocess
            image_t, adc_01, dwi_01, mismatch = preprocess_volume(
                adc_path, dwi_path)

            # GT mask
            gt_raw = load_volume_dhw(
                mask_path,
                target_shape=TARGET_SHAPE_DHW,
                is_mask=True,
                crop_from=CROP_EXTRA_SLICES_FROM,
            )
            gt_np  = (gt_raw > 0).astype(np.uint8)

            # Run inference ONCE (TTA handles flips internally)
            prob_map = infer_one_sample(
                model, image_t, patch_size, overlap,
                device, use_amp, use_tta)

            gt_vol_ml = compute_volume_ml(gt_np)
            print(f"  [{i+1:3d}/{len(eval_df)}] {name:<40}  "
                  f"GT vol={gt_vol_ml:.2f} mL  ...", end="", flush=True)

            # Evaluate at each threshold
            sample_rows = []
            for tau in thresholds:
                metrics = evaluate_sample_at_threshold(
                    prob_map, gt_np, mismatch, tau, min_cc_size)
                row_dict = {
                    "sample":    name,
                    "size_tau":  size_tau,
                    **metrics,
                }
                sample_rows.append(row_dict)
                all_rows.append(row_dict)

            # Summary for this sample (best threshold by Dice)
            best = max(sample_rows, key=lambda x: x["dice"])
            print(f"  best τ={best['threshold']}  "
                  f"dice={best['dice']:.4f}  "
                  f"det={best['detection_rate']:.2f}  "
                  f"causal={best['causal_causal_confidence']}")

            # ── Slice visualisations (at best threshold) ──────────────
            if save_slices:
                best_tau  = best["threshold"]
                best_pred = remove_small_components(
                    (prob_map > best_tau).astype(np.uint8),
                    min_size=min_cc_size)

                # 1. General slice grid
                plot_slice_inference(
                    name      = name,
                    adc_01    = adc_01,
                    dwi_01    = dwi_01,
                    mismatch  = mismatch,
                    prob_map  = prob_map,
                    pred_bin  = best_pred,
                    gt_np     = gt_np,
                    threshold = best_tau,
                    metrics   = best,
                    out_dir   = slice_vis_dir,
                )

                # 2. Causal mask slice breakdown
                causal_metrics = {
                    k.replace("causal_", ""): v
                    for k, v in best.items()
                    if k.startswith("causal_")
                }
                plot_causal_mask_slices(
                    name           = name,
                    dwi_01         = dwi_01,
                    mismatch       = mismatch,
                    prob_map       = prob_map,
                    pred_bin       = best_pred,
                    gt_np          = gt_np,
                    threshold      = best_tau,
                    causal_metrics = causal_metrics,
                    out_dir        = slice_vis_dir,
                )

        except Exception as e:
            print(f"\n  ⚠️  Error processing {name}: {e}")
            traceback.print_exc()
            continue

    if not all_rows:
        print("\n  ❌ No results generated. Check paths and split CSV.")
        return

    # ── Aggregate results ──────────────────────────────────────────────
    results_df  = pd.DataFrame(all_rows)
    results_csv = infer_dir / f"results_{args.split}.csv"
    results_df.to_csv(str(results_csv), index=False)
    print(f"\n  💾 Results saved → {results_csv}")

    # ── Per-threshold summary ──────────────────────────────────────────
    print(f"\n{'='*76}")
    print(f"  THRESHOLD SWEEP SUMMARY — v5 Continuous Size Penalty  "
          f"(τ_s={size_tau:.0f})")
    print(f"{'='*76}")
    print(f"  {'τ':>5} │ {'Dice':>8} │ {'DetRate':>8} │ "
          f"{'FP':>6} │ {'Missed':>7} │ {'HIGH%':>7}")
    print("  " + "─" * 56)

    summary_rows = []
    for tau in thresholds:
        grp      = results_df[results_df["threshold"] == tau]
        d        = grp["dice"].mean()
        dr       = grp["detection_rate"].mean()
        fp       = grp["n_false_pos"].mean()
        ms       = grp["n_missed"].mean()
        high_frac = (
            grp.get("causal_causal_confidence", pd.Series(dtype=str)) == "HIGH"
        ).mean()
        print(f"  {tau:>5.1f} │ {d:8.4f} │ {dr:8.4f} │ "
              f"{fp:6.1f} │ {ms:7.1f} │ {high_frac:7.1%}")
        summary_rows.append({
            "threshold":        tau,
            "mean_dice":        round(d,  4),
            "mean_detection":   round(dr, 4),
            "mean_fp":          round(fp, 2),
            "mean_missed":      round(ms, 2),
            "high_causal_frac": round(high_frac, 3),
            "size_tau":         size_tau,
        })

    print("  " + "─" * 56)

    best_tau_row = max(summary_rows, key=lambda x: x["mean_dice"])
    print(f"\n  ★  Best threshold by Dice: τ={best_tau_row['threshold']}  "
          f"(mean Dice={best_tau_row['mean_dice']:.4f})")

    summary_df  = pd.DataFrame(summary_rows)
    summary_csv = infer_dir / "threshold_summary.csv"
    summary_df.to_csv(str(summary_csv), index=False)
    print(f"  💾 Summary saved → {summary_csv}")

    # ── Causal analysis CSV ────────────────────────────────────────────
    causal_cols = [c for c in results_df.columns
                   if "causal" in c or c in ("sample", "threshold", "dice",
                                              "n_false_pos", "n_missed")]
    causal_df   = results_df[causal_cols].copy()
    causal_csv  = infer_dir / "causal_analysis.csv"
    causal_df.to_csv(str(causal_csv), index=False)
    print(f"  💾 Causal analysis → {causal_csv}")

    # Flag high-priority misses
    if "causal_high_priority_miss" in causal_df.columns:
        hp = causal_df[causal_df["causal_high_priority_miss"] == True]
        if len(hp) > 0:
            print(f"\n  ⚠️  HIGH-PRIORITY MISSES "
                  f"(strong causal signal, model missed):")
            for _, r in hp.iterrows():
                print(f"     {r['sample']:<40}  τ={r['threshold']}  "
                      f"dice={r['dice']:.4f}  "
                      f"missed_mismatch="
                      f"{r.get('causal_mismatch_in_missed_mean', 0):.3f}")

    # ── Plots ──────────────────────────────────────────────────────────
    plot_threshold_sweep(results_df, size_tau, infer_dir)
    plot_causal_analysis(causal_df, size_tau, infer_dir)

    # ── Save JSON summary ──────────────────────────────────────────────
    json_path = infer_dir / "inference_summary.json"
    with open(str(json_path), "w") as f:
        json.dump({
            "size_tau":         size_tau,           # v5: tau replaces threshold
            "split":            args.split,
            "n_samples":        len(eval_df),
            "best_threshold":   best_tau_row["threshold"],
            "best_mean_dice":   best_tau_row["mean_dice"],
            "threshold_table":  summary_rows,
        }, f, indent=2)
    print(f"  💾 JSON summary  → {json_path}")
    print(f"\n  ✅ Inference complete — τ_s={size_tau:.0f}  "
          f"split={args.split}\n")


# ══════════════════════════════════════════════════════════════════════
# SECTION 9: ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Inference for v5 continuous size-penalty model")
    p.add_argument("--model_dir",  required=True,
                   help="Directory containing best_model.pth and history.csv")
    p.add_argument("--split_csv",  required=True,
                   help="split_info.csv saved by training script")
    # v5: float tau instead of int size_threshold
    p.add_argument("--size_tau",   type=float, default=None,
                   help="SIZE_TAU the model was trained with (default: read from "
                        "checkpoint). Override only if needed.")
    p.add_argument("--split",      default="test",
                   choices=["train", "val", "test", "all"],
                   help="Which split to evaluate")
    p.add_argument("--gpu_id",     default="2",
                   help="Physical GPU ID (passed via CUDA_VISIBLE_DEVICES)")
    p.add_argument("--no_tta",     action="store_true",
                   help="Disable 8-flip TTA (faster, slightly lower performance)")
    p.add_argument("--no_slice_vis", action="store_true",
                   help="Skip per-sample slice PNG generation (faster, less disk)")
    return p.parse_args()


def main():
    args = parse_args()

    # GPU setup — must happen before any CUDA call
    _setup_gpu(args.gpu_id)

    print("\n" + "=" * 76)
    print(f"  INFERENCE — v5 Continuous Size Penalty  "
          f"τ_s={args.size_tau if args.size_tau else '(from ckpt)'}  "
          f"split={args.split}  GPU={args.gpu_id}")
    print("=" * 76)

    try:
        run_inference(args)
    except Exception:
        print("\n  ❌ Inference failed with exception:")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
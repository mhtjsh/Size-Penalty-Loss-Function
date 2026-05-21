"""Validation metrics and sliding-window inference utilities."""
from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import label as scipy_label

from stroke_seg.losses.stroke import _get_6conn_structure

_CONN = _get_6conn_structure()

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
    gt_labeled, n_gt = scipy_label(gt_binary_np.astype(np.uint8), structure=_CONN)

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
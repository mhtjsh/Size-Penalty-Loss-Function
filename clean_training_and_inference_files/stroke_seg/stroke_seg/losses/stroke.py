"""Stroke sweep and component losses."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import label as scipy_label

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
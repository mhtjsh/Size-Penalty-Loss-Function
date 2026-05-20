"""Composable ablation losses (Dice, Tversky, Focal, continuous size penalty)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from stroke_seg.losses.stroke import DiceLoss, FocalLoss

if TYPE_CHECKING:
    from stroke_seg.config.base import TrainConfig


class TverskyLoss(nn.Module):
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1e-5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred_logits: torch.Tensor, binary_mask: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(pred_logits)
        tp = (p * binary_mask).sum(dim=(2, 3, 4))
        fp = (p * (1.0 - binary_mask)).sum(dim=(2, 3, 4))
        fn = ((1.0 - p) * binary_mask).sum(dim=(2, 3, 4))
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        return 1.0 - tversky.mean()


class ContSizePenaltyLoss(nn.Module):
    def __init__(self, tau: float = 600.0, smooth: float = 1e-5):
        super().__init__()
        self.tau = tau
        self.smooth = smooth

    def forward(self, pred_logits: torch.Tensor, binary_mask: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(pred_logits)
        v_g = binary_mask.sum(dim=(1, 2, 3, 4))
        v_p = p.sum(dim=(1, 2, 3, 4))
        has_lesion = (v_g > 0).float()
        w = torch.exp(-v_g / self.tau)
        rel_error = torch.abs(v_p - v_g) / (v_g + self.smooth)
        per_sample = torch.clamp(w * rel_error, max=10.0) * has_lesion
        return per_sample.sum() / has_lesion.sum().clamp(min=1.0)


class AblationLoss(nn.Module):
    def __init__(self, weights_dict: dict[str, float], train: TrainConfig):
        super().__init__()
        self.active_keys = list(weights_dict.keys())
        self.weights = dict(weights_dict)
        modules: dict[str, nn.Module] = {}
        for key in self.active_keys:
            if key == "D":
                modules[key] = DiceLoss(smooth=train.dice_smooth)
            elif key == "T":
                modules[key] = TverskyLoss(
                    alpha=train.tversky_alpha,
                    beta=train.tversky_beta,
                    smooth=train.dice_smooth,
                )
            elif key == "F":
                modules[key] = FocalLoss(gamma=train.focal_gamma, alpha=train.focal_alpha)
            elif key == "S":
                modules[key] = ContSizePenaltyLoss(tau=train.size_tau, smooth=train.dice_smooth)
            else:
                raise ValueError(f"Unknown loss component: {key}")
        self.loss_modules = nn.ModuleDict(modules)
        self.last_components: dict[str, float] = {}

    def forward(self, pred_logits: torch.Tensor, binary_mask: torch.Tensor) -> torch.Tensor:
        total = torch.zeros((), device=pred_logits.device)
        self.last_components = {}
        for key in self.active_keys:
            loss_k = self.loss_modules[key](pred_logits, binary_mask)
            total = total + self.weights[key] * loss_k
            self.last_components[key] = float(loss_k.item())
        self.last_components["total"] = float(total.item())
        return total


def build_ablation_loss(weights: dict[str, float], train: TrainConfig) -> AblationLoss:
    return AblationLoss(weights, train)

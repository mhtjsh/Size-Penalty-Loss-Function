"""PyTorch Lightning module for stroke lesion segmentation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn

from stroke_seg.config.base import DataConfig, ModelConfig, TrainConfig
from stroke_seg.config.isles import ISLES_LOSS_COMBINATIONS
from stroke_seg.config.proprietary import PROPRIETARY_LOSS_COMBINATIONS
from stroke_seg.losses.ablation import build_ablation_loss
from stroke_seg.losses.stroke import StrokeLoss
from stroke_seg.metrics.segmentation import (
    compute_missed_lesion_rate,
    dice_score,
    remove_small_components,
)
from stroke_seg.models.attention_unet3d import AttentionUNet3D, build_model


class StrokeLightningModule(pl.LightningModule):
    def __init__(
        self,
        data: DataConfig,
        model_cfg: ModelConfig,
        train: TrainConfig,
        *,
        loss_weights: dict[str, float] | None = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["loss_weights"])
        self.data_cfg = data
        self.model_cfg = model_cfg
        self.train_cfg = train
        self.loss_weights = loss_weights

        self.model = build_model(data, model_cfg)
        self.criterion = self._build_criterion()
        self._val_patch_losses: list[float] = []
        self._val_dice_scores: list[float] = []
        self._val_missed_rates: list[float] = []

    def _build_criterion(self) -> nn.Module:
        t = self.train_cfg
        if t.loss_mode == "ablation":
            weights = self.loss_weights
            if weights is None:
                if t.loss_combo in ISLES_LOSS_COMBINATIONS:
                    weights = dict(ISLES_LOSS_COMBINATIONS[t.loss_combo])
                else:
                    from stroke_seg.config.proprietary import normalize_loss_combo
                    combo = normalize_loss_combo(t.loss_combo)
                    weights = dict(PROPRIETARY_LOSS_COMBINATIONS[combo])
            return build_ablation_loss(weights, t)
        return StrokeLoss(
            dice_w=t.dice_weight,
            blob_w=t.blob_weight,
            size_w=t.size_weight,
            size_thresh=t.size_threshold,
            dice_smooth=t.dice_smooth,
            blob_smooth=t.blob_smooth,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(x)

    def _shared_step(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = batch["image"]
        y = batch["label"]
        logits, pred = self(x)
        loss = self.criterion(logits, y)
        return loss, pred, y

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss, pred, y = self._shared_step(batch)
        if not torch.isfinite(loss) or loss.item() > 1e4:
            return torch.zeros((), device=loss.device, requires_grad=True)

        d = dice_score(pred, y)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True)
        self.log("train_dice", d, prog_bar=True, on_epoch=True)
        return loss

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int, dataloader_idx: int = 0) -> None:
        loss, pred, y = self._shared_step(batch)

        if dataloader_idx == 0:
            self._val_patch_losses.append(loss.item())
            return

        pred_bin = (pred[0, 0].detach().cpu().numpy() > 0.5).astype(np.uint8)
        gt_bin = y[0, 0].cpu().numpy().astype(np.uint8)
        pred_bin = remove_small_components(pred_bin, min_size=self.train_cfg.min_cc_size)
        smooth = 1e-5
        inter = (pred_bin * gt_bin).sum()
        union = pred_bin.sum() + gt_bin.sum()
        dice = (2.0 * inter + smooth) / (union + smooth)
        mr, _, _ = compute_missed_lesion_rate(
            pred_bin,
            gt_bin,
            overlap_threshold=self.train_cfg.missed_overlap_threshold,
            min_gt_cc_size=self.train_cfg.min_gt_cc_size,
        )
        self._val_dice_scores.append(float(dice))
        self._val_missed_rates.append(float(mr))

    def on_validation_epoch_start(self) -> None:
        self._val_patch_losses.clear()
        self._val_dice_scores.clear()
        self._val_missed_rates.clear()

    def on_validation_epoch_end(self) -> None:
        val_loss = float(np.mean(self._val_patch_losses)) if self._val_patch_losses else 0.0
        val_dice = float(np.mean(self._val_dice_scores)) if self._val_dice_scores else 0.0
        val_missed = float(np.mean(self._val_missed_rates)) if self._val_missed_rates else 0.0
        val_score = val_dice - self.train_cfg.missed_penalty_weight * val_missed

        self.log("val_loss", val_loss, prog_bar=True)
        self.log("val_dice", val_dice, prog_bar=True)
        self.log("val_missed_rate", val_missed, prog_bar=False)
        self.log("val_score", val_score, prog_bar=True)

    def configure_optimizers(self) -> dict[str, Any]:
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.train_cfg.learning_rate,
            weight_decay=self.train_cfg.weight_decay,
        )
        if self.trainer is None or self.trainer.datamodule is None:
            return opt

        steps = len(self.trainer.datamodule.train_dataloader())
        if steps <= 0:
            return opt
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=self.train_cfg.learning_rate,
            epochs=self.train_cfg.max_epochs,
            steps_per_epoch=steps,
            pct_start=self.train_cfg.onecycle_pct_start,
            div_factor=self.train_cfg.onecycle_div_factor,
            final_div_factor=self.train_cfg.onecycle_final_div_factor,
            anneal_strategy="cos",
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "interval": "step"},
        }

    def checkpoint_metadata(self) -> dict[str, Any]:
        t = self.train_cfg
        meta: dict[str, Any] = {
            "in_channels": self.data_cfg.image_channels,
            "base_filters": self.model_cfg.base_filters,
            "dropout": self.model_cfg.dropout,
            "model_id": t.model_id,
        }
        if t.loss_mode == "ablation":
            meta["loss_combo"] = t.loss_combo
            meta["size_tau"] = t.size_tau
        else:
            meta["size_threshold"] = t.size_threshold
        return meta

    def run_summary(self) -> dict[str, Any]:
        t = self.train_cfg
        out = {
            "model_id": t.model_id,
            "loss_mode": t.loss_mode,
            "dataset": self.data_cfg.dataset,
        }
        if t.loss_mode == "ablation":
            out["loss_combo"] = t.loss_combo
            out["size_tau"] = t.size_tau
        else:
            out["size_threshold"] = t.size_threshold
        return out

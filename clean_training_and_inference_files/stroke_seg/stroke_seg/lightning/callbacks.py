"""Training callbacks: EMA early stopping and best checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import Callback


class EMAEarlyStopping(Callback):
    """Stop when EMA-smoothed validation score stops improving."""

    def __init__(self, patience: int = 50, min_delta: float = 0.0003, ema_decay: float = 0.9):
        super().__init__()
        self.patience = patience
        self.min_delta = min_delta
        self.ema_decay = ema_decay
        self.counter = 0
        self.best_score: float | None = None
        self.best_epoch = 0
        self.ema_score: float | None = None

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        score = float(pl_module.trainer.callback_metrics.get("val_score", 0.0))
        if self.ema_score is None:
            self.ema_score = score
        else:
            self.ema_score = self.ema_decay * self.ema_score + (1 - self.ema_decay) * score

        pl_module.log("ema_val_score", self.ema_score, prog_bar=True)

        if self.best_score is None or self.ema_score > self.best_score + self.min_delta:
            self.best_score = self.ema_score
            self.best_epoch = trainer.current_epoch
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            trainer.should_stop = True


class BestCheckpointCallback(Callback):
    """Save best_model.pth compatible with legacy inference scripts."""

    def __init__(self, output_dir: str, monitor: str = "ema_val_score", mode: str = "max"):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.monitor = monitor
        self.mode = mode
        self.best_value: float | None = None

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        current = float(trainer.callback_metrics.get(self.monitor, float("-inf")))
        improved = (
            self.best_value is None
            or (self.mode == "max" and current > self.best_value)
            or (self.mode == "min" and current < self.best_value)
        )
        if not improved:
            return

        self.best_value = current
        self.output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": trainer.current_epoch + 1,
            "model_state_dict": pl_module.state_dict(),
            "ema_val_score": current,
            "val_dice": float(trainer.callback_metrics.get("val_dice", 0)),
            "val_score": float(trainer.callback_metrics.get("val_score", 0)),
            "val_missed_rate": float(trainer.callback_metrics.get("val_missed_rate", 0)),
        }
        payload.update(pl_module.checkpoint_metadata())
        torch.save(payload, self.output_dir / "best_model.pth")


class HistoryLoggerCallback(Callback):
    def __init__(self, output_dir: str):
        super().__init__()
        self.output_dir = Path(output_dir)
        self.history: dict[str, list[float]] = {}

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        for key in ("train_loss", "train_dice"):
            v = trainer.callback_metrics.get(key)
            if v is not None:
                self.history.setdefault(key, []).append(float(v))

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        for key in ("val_loss", "val_dice", "val_missed_rate", "val_score", "ema_val_score"):
            v = trainer.callback_metrics.get(key)
            if v is not None:
                self.history.setdefault(key, []).append(float(v))

    def on_fit_end(self, trainer, pl_module) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.output_dir / "history.npy", self.history)
        import pandas as pd
        pd.DataFrame(self.history).to_csv(self.output_dir / "history.csv", index=False)
        summary = {
            "best_ema_score": max(self.history.get("ema_val_score", [0]) or [0]),
            "total_epochs": len(self.history.get("train_loss", [])),
        }
        summary.update(pl_module.run_summary())
        with open(self.output_dir / "training_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

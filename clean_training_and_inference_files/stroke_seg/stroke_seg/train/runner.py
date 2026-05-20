"""Shared PyTorch Lightning Trainer factory."""

from __future__ import annotations

import os
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from stroke_seg.config.base import DataConfig, TrainConfig
from stroke_seg.data.datamodule import StrokeDataModule
from stroke_seg.lightning.callbacks import BestCheckpointCallback, EMAEarlyStopping, HistoryLoggerCallback
from stroke_seg.lightning.module import StrokeLightningModule


def set_seed(seed: int) -> None:
    import random
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_stroke(
    data: DataConfig,
    train: TrainConfig,
    model_cfg,
    *,
    loss_weights: dict[str, float] | None = None,
    fold_index: int | None = None,
    refresh_isles_manifest: bool = False,
    gpus: str | None = None,
) -> StrokeLightningModule:
    if gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus

    set_seed(data.seed)
    out_dir = Path(train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dm = StrokeDataModule(
        data,
        train,
        fold_index=fold_index,
        refresh_isles_manifest=refresh_isles_manifest,
    )
    module = StrokeLightningModule(data, model_cfg, train, loss_weights=loss_weights)

    callbacks: list[pl.Callback] = [
        LearningRateMonitor(logging_interval="step"),
        BestCheckpointCallback(str(out_dir), monitor="ema_val_score"),
        HistoryLoggerCallback(str(out_dir)),
    ]
    if train.early_stopping:
        callbacks.insert(
            1,
            EMAEarlyStopping(
                patience=train.early_stopping_patience,
                min_delta=train.early_stopping_min_delta,
                ema_decay=train.ema_decay,
            ),
        )
    if train.save_every_n_epochs > 0:
        callbacks.append(
            ModelCheckpoint(
                dirpath=out_dir / "checkpoints",
                filename="ckpt_epoch_{epoch:04d}",
                every_n_epochs=train.save_every_n_epochs,
                save_top_k=-1,
            )
        )

    trainer = pl.Trainer(
        max_epochs=train.max_epochs,
        accelerator="gpu" if _has_cuda() else "cpu",
        devices=1,
        precision=train.precision if _has_cuda() else 32,
        gradient_clip_val=train.gradient_clip,
        logger=TensorBoardLogger(save_dir=str(out_dir), name="tensorboard"),
        callbacks=callbacks,
        enable_checkpointing=True,
        deterministic=False,
    )
    trainer.fit(module, datamodule=dm)
    return module


def _has_cuda() -> bool:
    import torch
    return torch.cuda.is_available()

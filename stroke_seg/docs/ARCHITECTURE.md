# Architecture

## Overview

```mermaid
flowchart TB
    YAML[configs/*.yaml] --> Loader[config/yaml_loader.py]
    Loader --> DM[StrokeDataModule]
    Loader --> LM[StrokeLightningModule]
    DM --> Train[PyTorch Lightning Trainer]
    LM --> Train
    Train --> CKPT[best_model.pth]
    CKPT --> INF[inference/*.py]
    INF --> OUT[CSVs / PNGs / JSON]
```

## Package modules

### `stroke_seg/config/`

- **`base.py`** — `DataConfig`, `ModelConfig`, `TrainConfig` dataclasses.
- **`proprietary.py`**, **`isles.py`** — experiment-specific defaults and loss registries.
- **`yaml_loader.py`** — loads YAML, expands `${PROJECT_ROOT}`, merges into dataclasses.

### `stroke_seg/data/`

| Module | Role |
|--------|------|
| `volume_io.py` | Load `.npy` / NIfTI as `(D, H, W)`; crop/pad to target shape |
| `datasets.py` | `TriModalDataset`, `ISLESTriModalDataset`, DataLoader builders |
| `config_adapter.py` | Flattens data + train config for dataset augmentation fields |
| `multires_loader.py` | Alternates large/small patch loaders each step |
| `datamodule.py` | Lightning `StrokeDataModule` (train / dual val loaders) |
| `splits.py` | 80/10/10 split, 10-fold chunks, ISLES manifest builder |

### `stroke_seg/models/`

**`AttentionUNet3D`** — encoder (4× residual blocks) → ASPP bottleneck → decoder with attention gates → 1×1 logits. Returns `(logits, sigmoid_output)`.

### `stroke_seg/losses/`

| Module | Used for |
|--------|----------|
| `stroke.py` | Sweep: FocalDice + Blob + `SizePenaltyLoss` (thresholded) |
| `ablation.py` | Composable Dice / Tversky / Focal / continuous size penalty |

### `stroke_seg/lightning/`

- **`module.py`** — `training_step`, two-stage `validation_step` (patched loss + full-volume Dice/missed rate).
- **`callbacks.py`** — EMA early stopping, `best_model.pth` writer, history CSV.

### `stroke_seg/inference/`

| File | Purpose |
|------|---------|
| `metrics_proprietary.py` | Metrics + causal analysis (native volume size) |
| `metrics_isles.py` | Same for fixed 72×112×112 ISLES shape |
| `visual_proprietary.py` | Threshold sweep + slice PNGs (sweep models) |
| `visual_isles.py` | ISLES variant |

### `stroke_seg/train/runner.py`

`fit_stroke()` — builds Trainer, callbacks, TensorBoard logger, runs `trainer.fit()`.

## Training data flow

1. CSV lists paths to ADC, DWI, mask.
2. Dataset loads volumes, normalizes (p1–p99 → [0, 1]), augments (train only).
3. Random or lesion-centred patch extracted; mismatch recomputed from clipped ADC/DWI.
4. Batch `(B, 3, D, H, W)` → model → loss vs `(B, 1, D, H, W)` mask.

## Validation data flow

1. **Stage 0** (`dataloader_idx=0`): random patches, `pos_ratio=0` → val loss.
2. **Stage 1** (`dataloader_idx=1`): full volume per subject → threshold 0.5, min CC filter → Dice + missed lesion rate.

## Checkpoint schema (`best_model.pth`)

```python
{
    "epoch": int,
    "model_state_dict": OrderedDict,
    "val_dice": float,
    "val_score": float,
    "ema_val_score": float,
    "val_missed_rate": float,
    "in_channels": 3,
    "base_filters": 32,
    "dropout": 0.2,
    "model_id": int,
    # sweep:
    "size_threshold": int,
    # ablation:
    "loss_combo": str,
    "size_tau": float,
}
```

Inference reconstructs the model from these keys without importing training config.

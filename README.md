# 3D Acute Stroke Lesion Segmentation

## Size Penalty Loss Function
Repository for my thesis work done at KCDH Department IIT Bombay about novel loss function called as Size Penalty Loss Function .

Research codebase for **binary 3D stroke lesion segmentation** from **ADC**, **DWI**, and a derived **causal mismatch** channel. Training uses **PyTorch Lightning**; configuration is **YAML-first** for reproducibility.

Supports two data sources:

| Dataset | Format | Typical shape (D×H×W) |
|---------|--------|------------------------|
| **Proprietary / BVP** | NumPy `.npy` paths in CSV | 32 × 256 × 256 |
| **ISLES-2022** | NIfTI `.nii.gz` | 72 × 112 × 112 |

---

## Repository layout

```
mohit_code (isles and bvp)/
├── README.md                 ← this file
├── .gitignore
└── stroke_seg/               ← installable Python package + scripts
    ├── configs/              ← YAML experiment configs (edit these on new servers)
    ├── docs/                 ← detailed technical documentation
    ├── scripts/              ← CLI: train + infer
    ├── stroke_seg/           ← library source
    │   ├── config/           ← dataclasses + YAML loader
    │   ├── data/             ← datasets, DataModule, NIfTI I/O, splits
    │   ├── models/           ← AttentionUNet3D
    │   ├── losses/           ← sweep + ablation losses
    │   ├── metrics/          ← Dice, missed-lesion rate, sliding window
    │   ├── lightning/        ← LightningModule + callbacks
    │   ├── inference/        ← full-volume eval + visualisation
    │   └── train/            ← shared `fit_stroke()` runner
    ├── pyproject.toml
    └── requirements.txt
```

There are **no duplicate legacy training folders** — all logic lives under `stroke_seg/`.

---

## Installation

```bash
cd stroke_seg
pip install -e .
```

Dependencies: PyTorch, PyTorch Lightning, NumPy, SciPy, pandas, nibabel, TensorBoard, matplotlib, PyYAML (see `requirements.txt`).

---

## Data layout

Set the project root (all paths in YAML use this):

```bash
# Linux
export STROKE_PROJECT_ROOT=/home/mohit_joshi/Desktop

# Windows PowerShell
$env:STROKE_PROJECT_ROOT = "C:\path\to\your\data"
```

Expected structure:

```
$STROKE_PROJECT_ROOT/
├── csvs/
│   ├── dataset_adc_dwi.csv              # proprietary: columns adc, dwi, mask
│   └── isles2022_adc_dwi_mask.csv       # ISLES (auto-built if missing)
├── ISLES-2022/                          # ISLES NIfTI tree
│   ├── sub-*/
│   └── derivatives/
└── log_*/                               # training outputs (created automatically)
```

See [stroke_seg/docs/DATASETS.md](stroke_seg/docs/DATASETS.md) for CSV columns and NIfTI layout.

---

## Quick start

### Train

```bash
cd stroke_seg

# Proprietary: 5-model size-threshold sweep
python scripts/train_proprietary_sweep.py --model_id 1 --gpu 0

# Proprietary: 10-fold loss ablation (example: D+T, fold 0)
python scripts/train_proprietary_ablation.py --loss D+T --fold 0 --gpu 0

# ISLES: single-split ablation (FSD, DTS, DTF, TFS)
python scripts/train_isles_ablation.py --loss FSD --gpu 0 --refresh_manifest

# Sanity check (2 epochs)
python scripts/train_proprietary_sweep.py --sanity --model_id 1
```

Configs default to `configs/proprietary/sweep.yaml`, `configs/proprietary/ablation.yaml`, and `configs/isles/ablation.yaml`. Override with `--config path/to.yaml`.

### Infer

```bash
python scripts/infer_metrics.py --dataset proprietary \
  --model_dir "$STROKE_PROJECT_ROOT/log_change1/sweep_v4/model1_ts200" \
  --split_csv "$STROKE_PROJECT_ROOT/log_change1/sweep_v4/model1_ts200/split_info.csv" \
  --gpu 0

python scripts/infer_visual.py --dataset isles \
  --model_dir "$STROKE_PROJECT_ROOT/log_isles2022_ablation/FSD" \
  --split_csv "$STROKE_PROJECT_ROOT/log_isles2022_ablation/FSD/split_info.csv" \
  --model_id 1 --size_threshold 200 --gpu 0
```

---

## Experiments

| Experiment | Script | Config | Notes |
|------------|--------|--------|-------|
| Size sweep (5 models) | `train_proprietary_sweep.py` | `configs/proprietary/sweep.yaml` | Loss: FocalDice + Blob + thresholded SizePenalty; Ts = 200…600 |
| Loss ablation (14 combos) | `train_proprietary_ablation.py` | `configs/proprietary/ablation.yaml` | 10-fold sequential CV |
| ISLES ablation (4 combos) | `train_isles_ablation.py` | `configs/isles/ablation.yaml` | FSD, DTS, DTF, TFS; 80/10/10 split |

---

## Model summary

- **Architecture:** 3D Attention U-Net with ASPP bottleneck and attention gates (~14.5M parameters, `base_filters=32`, dropout `0.2`).
- **Input:** 3 channels — ADC, DWI, mismatch = `DWI × (1 − clip(ADC, 0, 1))`.
- **Output:** single-channel binary logits (sigmoid → lesion probability).
- **Selection metric:** `val_score = mean_Dice − 0.3 × missed_lesion_rate`, EMA-smoothed (decay 0.9) for early stopping and `best_model.pth`.

---

## Documentation index

| Document | Contents |
|----------|----------|
| [stroke_seg/docs/ARCHITECTURE.md](stroke_seg/docs/ARCHITECTURE.md) | Package modules and data flow |
| [stroke_seg/docs/TRAINING.md](stroke_seg/docs/TRAINING.md) | Training loop, losses, validation, checkpoints |
| [stroke_seg/docs/INFERENCE.md](stroke_seg/docs/INFERENCE.md) | Sliding window, TTA, metrics, causal analysis |
| [stroke_seg/docs/DATASETS.md](stroke_seg/docs/DATASETS.md) | Proprietary vs ISLES data conventions |
| [stroke_seg/configs/README.md](stroke_seg/configs/README.md) | YAML config reference |

---

## Outputs per training run

Under `{output_dir}/`:

| Artifact | Description |
|----------|-------------|
| `best_model.pth` | Best checkpoint (EMA val score) |
| `split_info.csv` or `split_ablation_foldXX.csv` | Train/val/test paths |
| `history.csv`, `history.npy` | Per-epoch metrics |
| `training_summary.json` | Run summary |
| `tensorboard/` | Scalar logs |
| `checkpoints/` | Periodic saves (every 25 epochs) |
| `inference/` | Created by infer scripts (CSVs, JSON, `slice_vis/`) |

---

## Reproducibility checklist

1. Set `STROKE_PROJECT_ROOT` to the same path on all machines.
2. Edit YAML under `configs/` — do not rely on hard-coded server paths in Python.
3. Use the same `seed` (default `42`) for comparable 80/10/10 splits.
4. For ablation, preserve CSV row order (no shuffle) so all 14 combos share identical folds.
5. Record `git commit` and config file hash when publishing results.

---

## Citation / contact

Internal research code. For questions about hyperparameters or dataset access, refer to the experiment YAML and `docs/TRAINING.md`.

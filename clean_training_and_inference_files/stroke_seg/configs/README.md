# Experiment configs (YAML)

These files are the **single source of truth** for hyperparameters. Python dataclasses in `stroke_seg/config/` provide defaults; YAML overrides them at runtime.

## Files

| File | Experiment |
|------|------------|
| `proprietary/sweep.yaml` | 5-model size-threshold sweep (NumPy volumes) |
| `proprietary/ablation.yaml` | 10-fold loss ablation (14 combos) |
| `isles/ablation.yaml` | ISLES-2022 single-split ablation (FSD, DTS, DTF, TFS) |
| `inference/metrics.yaml` | Inference defaults (overlap, TTA, thresholds) |

## Path variables

Use `${PROJECT_ROOT}` in paths. It resolves to:

1. Environment variable `STROKE_PROJECT_ROOT`, or
2. Default `/home/mohit_joshi/Desktop`

Example:

```yaml
dataset_csv: "${PROJECT_ROOT}/csvs/dataset_adc_dwi.csv"
```

## Usage

Training scripts load YAML by default; override with `--config`:

```bash
python scripts/train_proprietary_sweep.py --config configs/proprietary/sweep.yaml --model_id 1
python scripts/train_proprietary_ablation.py --config configs/proprietary/ablation.yaml --loss D+T --fold 0
python scripts/train_isles_ablation.py --config configs/isles/ablation.yaml --loss FSD
```

Edit YAML on a new server instead of editing Python `config_*.py` files in the legacy tree.

## Sweep model list

`proprietary/sweep.yaml` → `sweep.order` and `sweep.models` define training order and per-model `size_threshold` / `output_dir`, matching the legacy `Model1Config` … `Model5Config` sweep.

# Datasets

## Proprietary / BVP

### Files

| Item | Detail |
|------|--------|
| CSV | `${PROJECT_ROOT}/csvs/dataset_adc_dwi.csv` |
| Columns | `adc`, `dwi`, `mask` (paths to `.npy`) |
| Layout | Volumes stored as **(D, H, W)** float arrays |
| Typical size | 32 × 256 × 256 |

### Training config

- Patches: large `(32, 128, 128)`, small `(32, 64, 64)`
- No fixed crop at load time (native dimensions)

### Experiments

1. **Size sweep** — five models differing only in `size_threshold` (200–600 voxels).
2. **Loss ablation** — 14 loss combos, 10-fold sequential CV on CSV row order.

---

## ISLES-2022

### Directory layout

```
ISLES-2022/
├── sub-<ID>/
│   └── ses-0001/
│       └── dwi/
│           ├── sub-<ID>_ses-0001_adc.nii.gz
│           └── sub-<ID>_ses-0001_dwi.nii.gz
└── derivatives/
    └── sub-<ID>/
        └── ses-0001/
            └── sub-<ID>_ses-0001_msk.nii.gz
```

### Manifest CSV

Path: `${PROJECT_ROOT}/csvs/isles2022_adc_dwi_mask.csv`

| Column | Description |
|--------|-------------|
| `subject` | e.g. `sub-001` |
| `adc` | Absolute path to ADC NIfTI |
| `dwi` | Absolute path to DWI NIfTI |
| `mask` | Absolute path to lesion mask NIfTI |

Built automatically by `build_isles_manifest()` when training starts (use `--refresh_manifest` to rebuild).

### NIfTI convention

- File layout: **(X, Y, Z)**.
- Loaded as **(Z, X, Y) = (D, H, W)** to match proprietary code.
- Target shape **(72, 112, 112)** via crop/pad; default `crop_extra_slices_from: end` drops one depth slice when source has 73 slices.

### Training config

- Patches: large `(32, 112, 112)`, small `(32, 64, 64)`

### Experiments

Single 80/10/10 split; four loss combinations: **FSD**, **DTS**, **DTF**, **TFS**.

---

## Shared preprocessing

### Normalization

Per volume, per modality:

1. Clip to [p1, p99].
2. Linear scale to [0, 1].

### Mismatch (causal channel)

Computed after spatial/intensity augmentation:

```
mismatch = clip(DWI, 0, 1) * (1 - clip(ADC, 0, 1))
```

Never augmented directly — keeps ADC/DWI ratio consistent.

### Splits

| Experiment | Method |
|------------|--------|
| Sweep, ISLES | `seed=42`, 80% train / 10% val / 10% test |
| Proprietary ablation | 10 sequential chunks; fold k uses chunks (k−1) test, (k−2) val |

Split CSVs are written to each run’s `output_dir` for inference (`split_info.csv` or `split_ablation_foldXX.csv`).

### Lesion-weighted sampling

| GT lesion voxels | Sampler weight |
|------------------|----------------|
| 0 | 1.0 |
| 1–499 | 5.0 |
| 500–4999 | 3.0 |
| ≥ 5000 | 2.0 |

Weights apply per volume, expanded across patch indices.

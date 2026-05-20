# Inference

Inference runs full volumes through the trained **AttentionUNet3D** using sliding-window aggregation, optional **8-flip TTA**, threshold search, connected-component filtering, and **causal mismatch analysis**.

**Scripts:**

```bash
python scripts/infer_metrics.py --dataset proprietary|isles --model_dir DIR --split_csv CSV [--split test] [--gpu 0]
python scripts/infer_visual.py --dataset proprietary|isles --model_dir DIR --split_csv CSV --model_id N [--size_threshold 200] [--gpu 0]
```

**Implementation:** `stroke_seg/inference/metrics_*.py` and `visual_*.py`.

---

## 1. Preprocessing

Must match training exactly.

### Volume loading

| Dataset | Loading | Shape |
|---------|---------|-------|
| **ISLES** | NIfTI via `load_volume_dhw`; `crop_from="end"` | Fixed **(72, 112, 112)** |
| **Proprietary** | `.npy` via `load_volume_dhw` | Native (D, H, W); mask resized to image at eval if needed |

### Intensity normalization

Per volume, per channel:

1. Clip to percentiles p1 and p99.
2. Scale to [0, 1]: `(x − lo) / (hi − lo + ε)`.

### Mismatch channel

```
mismatch = DWI × (1 − clip(ADC, 0, 1))
mismatch = clip(mismatch, 0, 1)
```

| Scenario | Typical mismatch |
|----------|------------------|
| Acute stroke (DWI↑, ADC↓) | High (~1) |
| T2 shine-through (DWI↑, ADC↑) | Low (~0) |
| Chronic infarct (DWI↓, ADC↑) | Low (~0) |

### Tensor layout

Stacked input: shape **(1, 3, D, H, W)** — channels [ADC, DWI, mismatch].

---

## 2. Model loading

`best_model.pth` in `--model_dir` must exist. Architecture is rebuilt from checkpoint metadata:

- `in_channels`, `base_filters`, `dropout`
- `size_tau` (ablation) or legacy `size_threshold` (sweep)

Weights loaded with `strict=True`.

---

## 3. Sliding-window inference

### Patch sizes

| Dataset | Patch (D, H, W) |
|---------|-----------------|
| ISLES | (32, 112, 112) |
| Proprietary | (32, 128, 128) |

### Overlap

| Pipeline | Overlap |
|----------|---------|
| `infer_metrics` (ablation / cont size pen) | **0.75** |
| `infer_visual` (sweep) | **0.50** |

Stride = `patch × (1 − overlap)` per axis; last tile aligned to volume edge.

### Gaussian blending

Each patch prediction is weighted by a 3D Gaussian (σ=0.4, centred in patch). Accumulated probabilities are divided by the weight sum to remove tile seams.

---

## 4. Test-time augmentation (TTA)

Eight flip ensembles: none, flip D, H, W, and combinations DH, DW, HW, DHW.

For each flip: sliding window on flipped input → flip prediction back → accumulate mean.

Disable with `--no_tta` (faster, slightly lower Dice).

---

## 5. Post-processing

### Threshold sweep

Probabilities in [0, 1] are binarised at:

**τ ∈ {0.3, 0.4, 0.5, 0.6, 0.7}**

Best τ per run is the one maximising mean Dice on the evaluated split (recorded in `threshold_summary.csv`).

### Small-component removal

18-connected component analysis; remove predicted components with fewer than **5 voxels** (`min_cc_size`).

---

## 6. Evaluation metrics

### Volumetric

- **Dice:** `(2·TP + ε) / (2·TP + FP + FN + ε)` on binarised masks.
- **Volume (mL):** voxel count × ~0.00484 mL/voxel (default spacing assumption in code).

### Lesion-level detection

- GT lesions: connected components (6-connectivity in training metrics; 18-connectivity in some inference CC steps).
- **Detected:** ≥1 voxel overlap between GT component and prediction.
- **Missed:** GT components with insufficient overlap.
- **False positives:** predicted components with no GT overlap.

### Causal analysis

Mismatch statistics computed inside TP / FP / FN regions:

| Field | Meaning |
|-------|---------|
| `mismatch_in_pred_mean` | Mean mismatch under prediction |
| `mismatch_in_gt_mean` | Mean mismatch under GT |
| `mismatch_in_missed_mean` | Mismatch in missed GT lesions |
| `mismatch_in_fp_mean` | Mismatch in false-positive regions |

Confidence labels (HIGH / MEDIUM / LOW / FP_RISK) use thresholds on these means. High-priority misses flagged when `mismatch_in_missed_mean > 0.35` and lesion size &gt; 50 voxels.

---

## 7. Outputs

Written under `{model_dir}/inference/`:

| File | Description |
|------|-------------|
| `results_{split}.csv` | Per-sample metrics at each threshold |
| `causal_analysis.csv` | Causal statistics per sample |
| `threshold_summary.csv` | Mean Dice vs threshold |
| `inference_summary.json` | Aggregated summary |
| `slice_vis/` | PNG grids (unless `--no_slice_vis`) |

### Slice visualisations

- Up to **12** axial slices with GT or prediction present.
- **General grid:** ADC | DWI | Mismatch | Prob | Pred | GT | overlay.
- **Causal grid:** DWI | GT | Pred | Mismatch | TP/FP/FN overlay | signal bars.

---

## 8. Configuration

Defaults in `configs/inference/metrics.yaml` (overlap, TTA, thresholds). CLI flags override at runtime.

---

## 9. Example commands

```bash
# Proprietary ablation model — test split, metrics + causal
python scripts/infer_metrics.py \
  --dataset proprietary \
  --model_dir "$STROKE_PROJECT_ROOT/log_ablation/D+T/fold00" \
  --split_csv "$STROKE_PROJECT_ROOT/log_ablation/D+T/fold00/split_ablation_fold00.csv" \
  --split test --gpu 0

# ISLES FSD — no slice PNGs (faster)
python scripts/infer_metrics.py \
  --dataset isles \
  --model_dir "$STROKE_PROJECT_ROOT/log_isles2022_ablation/FSD" \
  --split_csv "$STROKE_PROJECT_ROOT/log_isles2022_ablation/FSD/split_info.csv" \
  --no_slice_vis --gpu 0

# Sweep model — visual threshold search
python scripts/infer_visual.py \
  --dataset proprietary \
  --model_dir "$STROKE_PROJECT_ROOT/log_change1/sweep_v4/model1_ts200" \
  --split_csv "$STROKE_PROJECT_ROOT/log_change1/sweep_v4/model1_ts200/split_info.csv" \
  --model_id 1 --size_threshold 200 --gpu 0
```

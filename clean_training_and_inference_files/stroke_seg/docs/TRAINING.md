# Training

All training runs through **PyTorch Lightning** (`scripts/train_*.py` → `fit_stroke()`). Hyperparameters live in **`configs/*.yaml`** unless overridden by CLI flags.

---

## Experiments

### 1. Proprietary size sweep

- **Config:** `configs/proprietary/sweep.yaml`
- **Script:** `scripts/train_proprietary_sweep.py`
- **Loss:** `1.0 × FocalDice + 0.5 × Blob + 0.2 × SizePenalty`
- **SizePenalty:** fires when GT lesion voxel count &lt; `size_threshold` (200, 300, 400, 500, 600 per model).
- **Split:** single 80/10/10, seed 42.
- **Order:** models 3 → 4 → 5 → 1 → 2 (configurable in YAML `sweep.order`).

### 2. Proprietary loss ablation

- **Config:** `configs/proprietary/ablation.yaml`
- **Script:** `scripts/train_proprietary_ablation.py --loss D+T --fold k`
- **14 combinations** of D (Dice), T (Tversky), F (Focal), S (continuous size, τ=600):

| Type | Combos |
|------|--------|
| Singles | D, T, F, S |
| Pairs | D+T, T+F, F+S, S+D, F+D, S+T |
| Triples | D+T+F, T+F+S, F+S+D, D+T+S |

- **Weights:** D=1, T=1, F=1, S=0.3 (S alone → 1.0).
- **Split:** 10-fold sequential (no shuffle). Fold `k`: test = chunk[(k−1)%10], val = chunk[(k−2)%10], train = other 8.

### 3. ISLES ablation

- **Config:** `configs/isles/ablation.yaml`
- **Script:** `scripts/train_isles_ablation.py --loss FSD`
- **Combos only:** FSD, DTS, DTF, TFS (same loss definitions as proprietary).
- **Split:** 80/10/10, seed 42.
- **Manifest:** built from `ISLES-2022/` if CSV missing (`--refresh_manifest`).

---

## Input pipeline

### Channels

1. **ADC** — percentile-normalised to [0, 1].
2. **DWI** — same normalization.
3. **Mismatch** — `DWI × (1 − clip(ADC, 0, 1))`, computed **after** augmentation from clipped ADC/DWI (never augmented directly).

### Normalization

Per volume: clip to [p1, p99], then scale to [0, 1].

### Patch sampling

| Setting | Proprietary | ISLES |
|---------|-------------|-------|
| Large patch | (32, 128, 128) | (32, 112, 112) |
| Small patch | (32, 64, 64) | (32, 64, 64) |
| Small-patch prob | 0.2 | 0.2 |
| Large pos_ratio | 0.7 | 0.7 |
| Small pos_ratio | 1.0 (lesion-centred) | 1.0 |
| Patches / volume / epoch | 10 | 10 |

### Augmentation (train only)

- **Spatial** (identical on ADC, DWI, mask): W/H flip P=0.5, D flip P=0.3, elastic P=0.15, background cutout P=0.2.
- **Intensity** (same parameters on ADC and DWI): scale/shift P=0.4, noise P=0.4, gamma P=0.3.

### Weighted sampling

Oversample by lesion size in GT mask:

| Bucket | Voxels | Weight |
|--------|--------|--------|
| Background | 0 | 1.0 |
| Tiny | &lt; 500 | 5.0 |
| Small | 500–5000 | 3.0 |
| Large | ≥ 5000 | 2.0 |

---

## Model

- **Name:** `AttentionUNet3D`
- **Parameters:** ~14.5M (`base_filters=32`)
- **Dropout:** 0.20
- **Deep supervision:** off
- **Bottleneck:** ASPP (dilations 1, 2, 4 + global pool)
- **Decoder:** attention-gated skip connections

---

## Loss components (ablation)

### DiceLoss

Soft Dice on sigmoid probabilities; smooth = 1e−5.

### TverskyLoss

α=0.3 (FP), β=0.7 (FN) — recall-biased for small lesions.

### FocalLoss

γ=2.0, α=0.25 on BCE.

### Continuous size penalty

`L = exp(−V_g / τ) × |V_p − V_g| / (V_g + ε)`, τ=600, clamped at 10× relative error; only samples with GT lesion.

### Sweep SizePenaltyLoss

Thresholded F1 on predicted vs GT volume when `V_g < T_s` (discrete thresholds per sweep model).

---

## Optimizer and schedule

| Setting | Value |
|---------|-------|
| Optimizer | AdamW |
| Learning rate | 3×10⁻⁴ |
| Weight decay | 10⁻⁴ |
| Gradient clip | 1.0 |
| Scheduler | OneCycleLR |
| Warmup fraction | 0.2 |
| div_factor | 25 |
| final_div_factor | 1000 |
| Annealing | cosine |

---

## Validation and model selection

### Stage 1 — patched val loss

- `pos_ratio = 0` (unbiased random patches).
- Same loss as training for comparable loss curves.

### Stage 2 — full-volume metrics

- One full volume per subject (batch size 1).
- Prediction: sigmoid &gt; 0.5, remove CC &lt; 10 voxels (configurable `min_gt_cc_size` for missed-rate GT filtering).
- **Dice** — global overlap.
- **Missed lesion rate** — fraction of GT connected components (≥10 voxels) with &lt;10% overlap with prediction.

### Composite score

```
val_score = val_dice − 0.3 × val_missed_rate
```

**EMA** with decay 0.9 drives early stopping and `best_model.pth`.

| Experiment | Early-stop patience |
|------------|---------------------|
| Sweep | 50 |
| Ablation | 40 |

---

## Training loop settings

| Setting | Default |
|---------|---------|
| Batch size | 18 |
| Max epochs | 400 |
| Workers | 16 (0 on Windows) |
| Precision | 16-mixed (GPU) |
| Checkpoint every | 25 epochs |
| TensorBoard | on |

---

## CLI reference

```bash
python scripts/train_proprietary_sweep.py [--config PATH] [--model_id N] [--gpu ID] [--sanity] [--no_infer]
python scripts/train_proprietary_ablation.py --loss COMBO [--fold N] [--config PATH] [--gpu ID] [--sanity]
python scripts/train_isles_ablation.py --loss FSD|DTS|DTF|TFS [--config PATH] [--gpu ID] [--refresh_manifest] [--sanity]
```

After sweep training (non-sanity), `train_proprietary_sweep.py` can spawn visual inference on a secondary GPU (`--no_infer` to disable).

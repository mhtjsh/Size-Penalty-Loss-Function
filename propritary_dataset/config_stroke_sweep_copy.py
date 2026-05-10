"""
config_stroke_sweep.py
======================
Configuration for 5-model SIZE_PENALTY_THRESHOLD sweep (v4).

Standard 80 / 10 / 10 train / val / test split — single split, NO 10-fold.
GPU assignment: training exclusively on GPU 1, inference on GPU 2 (fallback GPU 0).

Training order (ascending size threshold):
  Model 1  Ts = 200  ← narrowest, start here
  Model 2  Ts = 300
  Model 3  Ts = 400
  Model 4  Ts = 500
  Model 5  Ts = 600  ← broadest, trained last

Loss formula (v4 — distance loss REMOVED):
  L_total = 1.0 * L_Dice  +  0.5 * L_Blob  +  0.2 * L_Size
  Only L_Size changes threshold between models. All weights are FIXED.

Input channels (IMAGE_CHANNEL = 3):
  ch0 = ADC         — percentile-normalised to [0, 1]
  ch1 = DWI         — percentile-normalised to [0, 1]
  ch2 = Mismatch    — computed on-the-fly as dwi * (1 − clip(adc, 0, 1))
                      This is the CAUSAL STROKE SIGNATURE channel.
                      Augmentation applies SAME intensity params to ADC & DWI,
                      then mismatch is recomputed from augmented+clipped channels.

Key changes vs v3:
  - Distance transform loss: REMOVED entirely (no distance_target column in CSV)
  - Augmentation: SAME intensity params for ADC & DWI → mismatch recomputed
  - Elastic deformation: RE-ENABLED at P=0.15
  - Dropout: 0.1 → 0.20
  - n_patches: 4 → 6
  - MULTI_RES_SMALL_PROB: 0.4 → 0.2
  - Epochs: 300 → 400
  - Val: patched evaluation with pos_ratio=0.0 for fair loss comparison
  - EMA-smoothed val score for early stopping + model selection
  - Composite val_score = mean_Dice − 0.3 × missed_lesion_rate

What is NOT included (explicitly removed):
  - Deep supervision (no DS heads, no DS loss terms)
  - Modality dropout (all 3 channels always present)
  - Channel SE block
  - Cross-modal auxiliary loss
  - Tversky loss, Focal loss, Boundary loss, TopK loss
  - Distance transform loss (REMOVED in v4)

CHANGE ONLY THE 4 LINES MARKED BELOW WHEN MOVING TO A NEW SERVER.
"""

from pathlib import Path

# =====================================================================
# >>>  CHANGE THESE 4 LINES WHEN MOVING TO A NEW SERVER  <<<
# =====================================================================
PROJECT_ROOT   = Path("/home/mohit_joshi/Desktop")
TRAIN_GPU_ID   = "0"   # exclusive training GPU
INFER_GPU_ID   = "0"   # primary inference GPU (more free mem: 48-18 = 29 GB)
INFER_GPU_FB   = "0"   # fallback inference GPU
# =====================================================================


class BaseConfig:
    """
    Shared hyperparameters for all 5 sweep models.
    Subclasses override only MODEL_ID, SIZE_THRESHOLD, OUTPUT_DIR, MODEL_NAME.
    """

    # ── Dataset ────────────────────────────────────────────────────────────────
    # Using dataset_adc_dwi.csv (no distance_target column — distance loss removed)
    DATASET_CSV = str(PROJECT_ROOT / "csvs" / "dataset_adc_dwi.csv")
    OUTPUT_BASE = str(PROJECT_ROOT / "log_change1" / "sweep_v4")

    # ── Standard split (single, reproducible) ─────────────────────────────────
    TRAIN_RATIO = 0.80
    VAL_RATIO   = 0.10
    TEST_RATIO  = 0.10
    SEED        = 42

    # ── Volume dimensions (after preprocessing) ────────────────────────────────
    IMAGE_DEPTH   = 32
    IMAGE_HEIGHT  = 256
    IMAGE_WIDTH   = 256
    IMAGE_CHANNEL = 3     # ADC + DWI + Mismatch (causal stroke signature)
    NUM_CLASSES   = 1

    # ── Multi-resolution patch sampling ────────────────────────────────────────
    # Large patch: context, 80% of training steps
    # Small patch: precision on lesion, 20% of training steps (always centred)
    # Small patches always use pos_ratio=1.0 (forced lesion-centred)
    PATCH_SIZE           = (32, 128, 128)   # large — context
    PATCH_SIZE_SMALL     = (32,  64,  64)   # small — fine lesion detail
    MULTI_RES_SMALL_PROB = 0.2              # P(use small patch) per step
    POS_RATIO            = 0.7              # for large patch: 70% centred on lesion
    N_PATCHES            = 10                # virtual copies per volume per epoch

    # ── Val patched evaluation ─────────────────────────────────────────────────
    VAL_POS_RATIO   = 0.0    # fully random patches for val loss (no lesion bias)
    VAL_N_PATCHES   = 10      # patches per volume for val loss computation

    # ── Size-stratified weighted sampler ───────────────────────────────────────
    # Oversamples tiny lesions (the primary failure cases)
    USE_WEIGHTED_SAMPLER = True
    LESION_WEIGHT_TINY   = 5.0    # < 500 voxels (~2.4 mL)
    LESION_WEIGHT_SMALL  = 3.0    # 500–5000 voxels
    LESION_WEIGHT_LARGE  = 2.0    # ≥ 5000 voxels
    # No-lesion volumes: weight = 1.0 (implicit)

    # ── Model ──────────────────────────────────────────────────────────────────
    MODEL_NAME           = "AttentionUNet3D"
    BASE_FILTERS         = 32
    DROPOUT              = 0.20   # increased from 0.1 for better regularisation
    USE_DEEP_SUPERVISION = False   # REMOVED — not used anywhere

    # ── Input normalisation ────────────────────────────────────────────────────
    # Applied on-the-fly in __getitem__: clip to [p1, p99] → scale to [0, 1]
    NORM_LO_PCT = 1
    NORM_HI_PCT = 99

    # ── Loss weights (v4: distance loss REMOVED) ──────────────────────────────
    # L_total = DICE_WEIGHT * L_Dice  +  BLOB_WEIGHT * L_Blob  +  SIZE_WEIGHT * L_Size
    DICE_WEIGHT     = 1.0
    BLOB_WEIGHT     = 0.5
    SIZE_WEIGHT     = 0.2   # weight of L_Size — FIXED, threshold sweeps below

    # SIZE_THRESHOLD: voxel count below which SizePenaltyLoss fires.
    # 1 voxel ≈ 0.8984 × 0.8984 × 6.0 mm³ ≈ 4.84 mm³ ≈ 0.00484 mL
    # Overridden per model:
    SIZE_THRESHOLD = 200    # placeholder; each subclass overrides this

    # ── BlobLoss: 6-connectivity structure for CC ──────────────────────────────
    BLOB_SMOOTH = 1e-5
    DICE_SMOOTH = 1e-5

    # ── Optimizer ──────────────────────────────────────────────────────────────
    OPTIMIZER     = "adamw"
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY  = 1e-4
    GRADIENT_CLIP = 1.0

    # ── LR Scheduler ───────────────────────────────────────────────────────────
    LR_SCHEDULER              = "onecycle"
    ONECYCLE_PCT_START        = 0.2    # 20% warmup
    ONECYCLE_DIV_FACTOR       = 25     # start_lr = max_lr / 25
    ONECYCLE_FINAL_DIV_FACTOR = 1000   # end_lr   = max_lr / 1000

    # ── Early stopping (EMA-smoothed composite val score) ──────────────────────
    EARLY_STOPPING           = True
    EARLY_STOPPING_PATIENCE  = 50
    EARLY_STOPPING_MIN_DELTA = 0.0003
    EMA_DECAY                = 0.9    # EMA smoothing for val score

    # ── Composite val score for model selection ────────────────────────────────
    # val_score = mean_Dice - MISSED_PENALTY_WEIGHT * missed_lesion_rate
    MISSED_PENALTY_WEIGHT    = 0.3
    MISSED_OVERLAP_THRESHOLD = 0.1    # 10% overlap counts as detected
    MIN_GT_CC_SIZE           = 10     # skip GT CCs < 10 voxels (annotation noise)

    # ── Augmentation ───────────────────────────────────────────────────────────
    # Spatial augs applied IDENTICALLY to all channels + mask
    # Intensity augs applied with SAME parameters to ADC and DWI jointly
    # Mismatch recomputed from augmented+clipped ADC, DWI (never augmented directly)
    AUGMENT            = True
    AUG_FLIP_PROB      = 0.5
    AUG_INTENSITY_PROB = 0.4    # reduced from 0.6 for more stable mismatch signal
    AUG_NOISE_PROB     = 0.4
    AUG_GAMMA_PROB     = 0.3
    AUG_CUTOUT_PROB    = 0.2
    AUG_ELASTIC_PROB   = 0.15   # RE-ENABLED — critical for medical image generalisation

    # ── Inference / post-processing ────────────────────────────────────────────
    USE_TTA              = True    # 8-flip test-time augmentation
    MIN_CC_SIZE          = 5     # remove predicted blobs smaller than this
    INFERENCE_OVERLAP    = 0.75    # sliding window overlap
    INFERENCE_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]

    # ── Mixed precision ─────────────────────────────────────────────────────────
    USE_AMP = True

    # ── Training loop ────────────────────────────────────────────────────────────
    BATCH_SIZE       = 18
    NUM_WORKERS      = 16
    EPOCHS           = 400
    SAVE_CHECKPOINTS = True
    SAVE_EVERY       = 25

    # ── GPU IDs (passed to subprocess for inference) ────────────────────────────
    TRAIN_GPU_ID = TRAIN_GPU_ID
    INFER_GPU_ID = INFER_GPU_ID
    INFER_GPU_FB = INFER_GPU_FB

    # ── Placeholder — overridden per model ────────────────────────────────────
    MODEL_ID   = 0
    OUTPUT_DIR = str(PROJECT_ROOT / "log_change1" / "sweep_v4" / "model0")


# ─────────────────────────────────────────────────────────────────────────────
# 5 Model Configs — differ ONLY in SIZE_THRESHOLD (and ID / OUTPUT_DIR / NAME)
# Training order: 1 → 2 → 3 → 4 → 5  (Ts ascending: 200 → 600)
# ─────────────────────────────────────────────────────────────────────────────

class Model1Config(BaseConfig):
    """
    Ts = 200 vox ≈ 0.97 mL
    Narrowest: penalises only very tiny lesions (<1 mL).
    """
    MODEL_ID       = 1
    SIZE_THRESHOLD = 200
    OUTPUT_DIR     = str(PROJECT_ROOT / "log_change1" / "sweep_v4" / "model1_ts200")
    MODEL_NAME     = "AttentionUNet3D_ts200"


class Model2Config(BaseConfig):
    """
    Ts = 300 vox ≈ 1.45 mL
    Covers <0.5 mL target (103–500 vox at this spacing).
    """
    MODEL_ID       = 2
    SIZE_THRESHOLD = 300
    OUTPUT_DIR     = str(PROJECT_ROOT / "log_change1" / "sweep_v4" / "model2_ts300")
    MODEL_NAME     = "AttentionUNet3D_ts300"


class Model3Config(BaseConfig):
    """
    Ts = 400 vox ≈ 1.94 mL
    """
    MODEL_ID       = 3
    SIZE_THRESHOLD = 400
    OUTPUT_DIR     = str(PROJECT_ROOT / "log_change1" / "sweep_v4" / "model3_ts400")
    MODEL_NAME     = "AttentionUNet3D_ts400"


class Model4Config(BaseConfig):
    """
    Ts = 500 vox ≈ 2.42 mL
    Mid-range threshold.
    """
    MODEL_ID       = 4
    SIZE_THRESHOLD = 500
    OUTPUT_DIR     = str(PROJECT_ROOT / "log_change1" / "sweep_v4" / "model4_ts500")
    MODEL_NAME     = "AttentionUNet3D_ts500"


class Model5Config(BaseConfig):
    """
    Ts = 600 vox ≈ 2.90 mL
    Broadest threshold — penalises lesions up to ~3 mL.
    """
    MODEL_ID       = 5
    SIZE_THRESHOLD = 600
    OUTPUT_DIR     = str(PROJECT_ROOT / "log_change1" / "sweep_v4" / "model5_ts600")
    MODEL_NAME     = "AttentionUNet3D_ts600"


# Ordered list — training will iterate this in order (ascending Ts)
SWEEP_ORDER = [Model3Config, Model4Config, Model5Config, Model1Config, Model2Config]


def get_sweep_configs():
    """Return list of instantiated model configs in training order."""
    return [C() for C in SWEEP_ORDER]


def get_config_by_model_id(model_id: int):
    """Return instantiated config for a specific model ID (1–5)."""
    for C in SWEEP_ORDER:
        if C.MODEL_ID == model_id:
            return C()
    raise ValueError(f"Model ID {model_id} not found. Available: 1–5.")


def print_config(cfg):
    w = 76
    print(f"\n{'='*w}")
    print(f"  STROKE SWEEP v4 — Model {cfg.MODEL_ID} ({cfg.MODEL_NAME})")
    print(f"{'='*w}")
    print(f"  Dataset CSV      : {cfg.DATASET_CSV}")
    print(f"  Output Dir       : {cfg.OUTPUT_DIR}")
    print(f"  Split            : train={int(cfg.TRAIN_RATIO*100)}%  "
          f"val={int(cfg.VAL_RATIO*100)}%  "
          f"test={int(cfg.TEST_RATIO*100)}%  seed={cfg.SEED}")
    print(f"  Channels (3)     : ADC | DWI | Mismatch[causal]")
    print(f"  Normalization    : percentile p{cfg.NORM_LO_PCT}-p{cfg.NORM_HI_PCT} → [0,1]")
    print(f"  Patch large      : {cfg.PATCH_SIZE}  pos={cfg.POS_RATIO}  "
          f"n_patches={cfg.N_PATCHES}")
    print(f"  Patch small      : {cfg.PATCH_SIZE_SMALL}  pos=1.0  "
          f"prob={cfg.MULTI_RES_SMALL_PROB}")
    print(f"  Val patches      : pos={cfg.VAL_POS_RATIO}  "
          f"n_patches={cfg.VAL_N_PATCHES}")
    print(f"  Sampler weights  : tiny={cfg.LESION_WEIGHT_TINY}×  "
          f"small={cfg.LESION_WEIGHT_SMALL}×  "
          f"large={cfg.LESION_WEIGHT_LARGE}×  bg=1×")
    print(f"  Model            : {cfg.MODEL_NAME}  filters={cfg.BASE_FILTERS}  "
          f"dropout={cfg.DROPOUT}  DeepSup=OFF")
    print(f"  Loss weights     : Dice×{cfg.DICE_WEIGHT}  Blob×{cfg.BLOB_WEIGHT}  "
          f"Size×{cfg.SIZE_WEIGHT}  (no distance)")
    print(f"  Size threshold   : {cfg.SIZE_THRESHOLD} vox  "
          f"≈ {cfg.SIZE_THRESHOLD * 0.00484:.2f} mL")
    print(f"  Batch / Epochs   : {cfg.BATCH_SIZE} / {cfg.EPOCHS}  "
          f"workers={cfg.NUM_WORKERS}")
    print(f"  Optimizer        : {cfg.OPTIMIZER}  lr={cfg.LEARNING_RATE}  "
          f"wd={cfg.WEIGHT_DECAY}")
    print(f"  Scheduler        : {cfg.LR_SCHEDULER}  "
          f"pct_start={cfg.ONECYCLE_PCT_START}")
    print(f"  AMP / TTA        : {cfg.USE_AMP} / {cfg.USE_TTA}")
    print(f"  MinCC size       : {cfg.MIN_CC_SIZE} vox")
    print(f"  Inf thresholds   : {cfg.INFERENCE_THRESHOLDS}")
    print(f"  EarlyStop        : patience={cfg.EARLY_STOPPING_PATIENCE}  "
          f"min_delta={cfg.EARLY_STOPPING_MIN_DELTA}  "
          f"EMA={cfg.EMA_DECAY}")
    print(f"  Val score        : Dice - {cfg.MISSED_PENALTY_WEIGHT}×missed_rate  "
          f"(overlap≥{cfg.MISSED_OVERLAP_THRESHOLD}, minCC≥{cfg.MIN_GT_CC_SIZE})")
    print(f"  Elastic deform   : P={cfg.AUG_ELASTIC_PROB}")
    print(f"  GPU train/infer  : {cfg.TRAIN_GPU_ID} / {cfg.INFER_GPU_ID} "
          f"(fb={cfg.INFER_GPU_FB})")
    print(f"{'='*w}")

"""
config_ablation_kfold.py
========================
Configuration and loss-function definitions for the 10-fold cross-validation
loss-function ablation study.

14 combinations are studied (4 single, 6 pairs, 4 triples):

  Single  : D   T   F   S
  Pairs   : D+T   T+F   F+S   S+D   F+D   S+T
  Triples : D+T+F   T+F+S   F+S+D   D+T+S

  D = DiceLoss
  T = TverskyLoss   (α=0.3 · FP,  β=0.7 · FN  — recall-biased)
  F = FocalLoss     (γ=2.0,  α_f=0.25)
  S = ContSizePenaltyLoss   (τ=600 vox, fully continuous — NO hard threshold)

Loss weights (consistent across all combinations):
  D → 1.0   T → 1.0   F → 1.0   S → 0.3   (S is always supplementary)
  When S is used solo its weight is raised to 1.0.

Fold layout (201 samples, 10 folds, NO shuffle — CSV order preserved):
  numpy.array_split → 10 sequential chunks of ~20 each
  fold k : test = chunk[(k−1)%10]   val = chunk[(k−2)%10]   train = remaining 8

  ALL 14 loss combinations see IDENTICAL folds  →  fair comparison.

CHANGE ONLY THE 4 LINES MARKED BELOW WHEN MOVING TO A NEW SERVER.
"""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from pathlib import Path
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# >>>  CHANGE THESE 4 LINES WHEN MOVING TO A NEW SERVER  <<<
# =====================================================================
PROJECT_ROOT   = Path("/home/mohit_joshi/Desktop")
TRAIN_GPU_ID   = "0"
INFER_GPU_ID   = "0"
INFER_GPU_FB   = "0"
# =====================================================================

N_FOLDS = 10


# ══════════════════════════════════════════════════════════════════════
# SECTION 1: INDIVIDUAL LOSS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════

class DiceLoss(nn.Module):
    """
    Soft Dice loss.  L_dice = 1 − (2·|P∩G| + ε) / (|P| + |G| + ε)
    Computed per sample, averaged over batch.
    Sigmoid applied internally to logits.
    """
    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred_logits: torch.Tensor,
                binary_mask: torch.Tensor) -> torch.Tensor:
        p     = torch.sigmoid(pred_logits)
        inter = (p * binary_mask).sum(dim=(2, 3, 4))
        union = p.sum(dim=(2, 3, 4)) + binary_mask.sum(dim=(2, 3, 4))
        dice  = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class TverskyLoss(nn.Module):
    """
    Tversky loss — recall-biased variant of Dice for medical segmentation.

    Tversky index = TP / (TP + α·FP + β·FN)
    TverskyLoss   = 1 − Tversky index

    α=0.3  β=0.7  : penalises false negatives 2.3× more than false positives.
    This is the standard recommendation for stroke / small-lesion segmentation
    where missing a lesion is more costly than a spurious prediction.
    """
    def __init__(self, alpha: float = 0.3, beta: float = 0.7,
                 smooth: float = 1e-5):
        super().__init__()
        self.alpha  = alpha
        self.beta   = beta
        self.smooth = smooth

    def forward(self, pred_logits: torch.Tensor,
                binary_mask: torch.Tensor) -> torch.Tensor:
        p  = torch.sigmoid(pred_logits)
        tp = (p * binary_mask).sum(dim=(2, 3, 4))
        fp = (p * (1.0 - binary_mask)).sum(dim=(2, 3, 4))
        fn = ((1.0 - p) * binary_mask).sum(dim=(2, 3, 4))
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        return 1.0 - tversky.mean()


class FocalLoss(nn.Module):
    """
    Binary Focal loss for segmentation.
    L_focal = −αt·(1−pt)^γ · log(pt)

    γ=2.0  : down-weights easy (well-classified) voxels — focuses on hard ones.
    α=0.25 : down-weights the dominant background class to combat class imbalance.
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred_logits: torch.Tensor,
                binary_mask: torch.Tensor) -> torch.Tensor:
        p  = torch.sigmoid(pred_logits)
        p  = torch.clamp(p, 1e-6, 1.0 - 1e-6)

        pt      = torch.where(binary_mask == 1, p, 1.0 - p)
        alpha_t = torch.where(binary_mask == 1,
                              torch.full_like(p, self.alpha),
                              torch.full_like(p, 1.0 - self.alpha))
        focal_w = alpha_t * (1.0 - pt) ** self.gamma

        bce  = F.binary_cross_entropy_with_logits(
            pred_logits, binary_mask, reduction="none")
        return (focal_w * bce).mean()


class ContSizePenaltyLoss(nn.Module):
    """
    Continuous size-penalty loss (v5) — NO hard thresholds.

    L_size = exp(−V_g / τ_s) · |V_p − V_g| / (V_g + ε)

      V_g  = GT lesion volume (voxel count)
      V_p  = predicted volume (soft sum of sigmoid outputs)
      τ_s  = SIZE_TAU (600) — characteristic decay scale

    Weight function w(V_g) = exp(−V_g / τ_s):
      V_g ≪ τ_s  →  w ≈ 1.0   (strong penalty for tiny lesions)
      V_g ≈ τ_s  →  w ≈ 0.37  (moderate — transition zone)
      V_g ≫ τ_s  →  w ≈ 0.0   (negligible for large lesions)

    This prevents the model collapsing to "predict nothing" for small lesions
    without introducing any hard threshold or binary switch.
    Fully differentiable.  Only fires on samples that HAVE a lesion.
    """
    def __init__(self, tau: float = 600.0, smooth: float = 1e-5):
        super().__init__()
        self.tau    = tau
        self.smooth = smooth

    def forward(self, pred_logits: torch.Tensor,
                binary_mask: torch.Tensor) -> torch.Tensor:
        p   = torch.sigmoid(pred_logits)
        eps = self.smooth

        V_g = binary_mask.sum(dim=(1, 2, 3, 4))   # (B,)
        V_p = p.sum(dim=(1, 2, 3, 4))             # (B,)

        # Only penalise samples that have a lesion
        # (V_g = 0 → background sample → Dice handles it; size penalty would
        #  produce unbounded gradients for empty GT)
        has_lesion = (V_g > 0).float()             # (B,)

        # Continuous exponential weight — smooth decay, no threshold
        w = torch.exp(-V_g / self.tau)

        # Relative volume error (safe: V_g > 0 guaranteed by has_lesion mask)
        rel_error = torch.abs(V_p - V_g) / (V_g + eps)

        # Clamp at 10× relative error: beyond this the gradient direction is
        # the same but magnitude would explode — clamping provides stability
        per_sample = torch.clamp(w * rel_error, max=10.0) * has_lesion

        n_with_lesion = has_lesion.sum().clamp(min=1.0)
        return per_sample.sum() / n_with_lesion


# ══════════════════════════════════════════════════════════════════════
# SECTION 2: ABLATION LOSS COMBINATOR
# ══════════════════════════════════════════════════════════════════════

class AblationLoss(nn.Module):
    """
    Flexible loss combinator for the ablation study.

    Instantiate via  build_ablation_loss(combo_str, config)  rather than
    constructing directly.

    Attributes:
        active_keys   : ordered list of component abbreviations, e.g. ["D","T","S"]
        last_components : dict updated after each forward pass:
                          {"D": float, "T": float, ..., "total": float}
    """

    def __init__(self, weights_dict: dict[str, float], config):
        """
        weights_dict : {"D": 1.0, "T": 1.0, "S": 0.3}  — only active keys
        """
        super().__init__()
        self.active_keys = list(weights_dict.keys())
        self.weights     = dict(weights_dict)

        # Build individual loss functions
        _losses: dict[str, nn.Module] = {}
        for key in self.active_keys:
            if key == "D":
                _losses[key] = DiceLoss(smooth=config.DICE_SMOOTH)
            elif key == "T":
                _losses[key] = TverskyLoss(
                    alpha=config.TVERSKY_ALPHA,
                    beta=config.TVERSKY_BETA,
                    smooth=config.DICE_SMOOTH,
                )
            elif key == "F":
                _losses[key] = FocalLoss(
                    gamma=config.FOCAL_GAMMA,
                    alpha=config.FOCAL_ALPHA,
                )
            elif key == "S":
                _losses[key] = ContSizePenaltyLoss(
                    tau=config.SIZE_TAU,
                    smooth=config.DICE_SMOOTH,
                )
            else:
                raise ValueError(f"Unknown loss component: '{key}'")

        # Register as ModuleDict so parameters are properly tracked
        self.loss_modules     = nn.ModuleDict(_losses)
        self.last_components: dict = {}

    def forward(self, pred_logits: torch.Tensor,
                binary_mask: torch.Tensor) -> torch.Tensor:
        total = torch.zeros(1, device=pred_logits.device).squeeze()
        self.last_components = {}

        for key in self.active_keys:
            l_k = self.loss_modules[key](pred_logits, binary_mask)
            w_k = self.weights[key]
            total = total + w_k * l_k
            self.last_components[key] = l_k.item()

        self.last_components["total"] = total.item()
        return total

    def __repr__(self):
        parts = [f"{k}×{self.weights[k]:.2f}" for k in self.active_keys]
        return f"AblationLoss({' + '.join(parts)})"


# ══════════════════════════════════════════════════════════════════════
# SECTION 3: LOSS COMBINATION REGISTRY
# ══════════════════════════════════════════════════════════════════════
#
# Weights: primary losses (D, T, F) at 1.0 so they contribute equally.
#          S at 0.3 when combined (auxiliary penalty); 1.0 when solo.
# This ensures all primary signals have equal magnitude and S is always
# a supplementary term — making combinations directly interpretable.
# ──────────────────────────────────────────────────────────────────────

LOSS_COMBINATIONS: OrderedDict[str, dict[str, float]] = OrderedDict([
    # ── Single ─────────────────────────────────────────────────────────
    ("D",     {"D": 1.0}),
    ("T",     {"T": 1.0}),
    ("F",     {"F": 1.0}),
    ("S",     {"S": 1.0}),               # solo: full weight
    # ── Pairs ──────────────────────────────────────────────────────────
    ("D+T",   {"D": 1.0, "T": 1.0}),
    ("T+F",   {"T": 1.0, "F": 1.0}),
    ("F+S",   {"F": 1.0, "S": 0.3}),
    ("S+D",   {"S": 0.3, "D": 1.0}),
    ("F+D",   {"F": 1.0, "D": 1.0}),
    ("S+T",   {"S": 0.3, "T": 1.0}),
    # ── Triples ────────────────────────────────────────────────────────
    ("D+T+F", {"D": 1.0, "T": 1.0, "F": 1.0}),
    ("T+F+S", {"T": 1.0, "F": 1.0, "S": 0.3}),
    ("F+S+D", {"F": 1.0, "S": 0.3, "D": 1.0}),
    ("D+T+S", {"D": 1.0, "T": 1.0, "S": 0.3}),
])

# Stable integer ID for each combo (1-based) — used as --model_id in
# infer_stroke_sweep_visual.py to keep filenames meaningful
COMBO_TO_ID: dict[str, int] = {
    combo: idx + 1 for idx, combo in enumerate(LOSS_COMBINATIONS)
}
ID_TO_COMBO: dict[int, str] = {v: k for k, v in COMBO_TO_ID.items()}

VALID_COMBOS = list(LOSS_COMBINATIONS.keys())


def build_ablation_loss(combo: str, config) -> AblationLoss:
    """
    Instantiate AblationLoss for a given combo string, e.g. 'D+T+S'.
    Raises ValueError for unknown combos.
    """
    if combo not in LOSS_COMBINATIONS:
        raise ValueError(
            f"Unknown loss combo '{combo}'. "
            f"Valid options: {VALID_COMBOS}"
        )
    return AblationLoss(LOSS_COMBINATIONS[combo], config)


# ══════════════════════════════════════════════════════════════════════
# SECTION 4: BASE CONFIGURATION
# ══════════════════════════════════════════════════════════════════════

class BaseAblationConfig:
    """
    Shared hyperparameters for ALL 14 loss-combination runs.

    These values are frozen across the ablation study so that every
    model sees identical data, architecture, optimiser, and augmentation.
    Only the loss function changes — controlled by LOSS_COMBO.

    GPU IDs (server-specific) are injected at runtime via CLI args
    --train_gpu / --infer_gpu in train_ablation_kfold.py; the class
    attributes here serve as defaults if CLI args are absent.
    """

    # ── Paths ──────────────────────────────────────────────────────────
    DATASET_CSV = str(PROJECT_ROOT / "csvs" / "dataset_adc_dwi.csv")
    OUTPUT_BASE = str(PROJECT_ROOT / "log_ablation")   # ablation root dir

    # ── K-fold settings ────────────────────────────────────────────────
    N_FOLDS     = N_FOLDS
    USE_SHUFFLE = False    # sequential CSV order — NO random shuffle

    # ── Split ratios (informational; determined by chunk counts) ───────
    TRAIN_RATIO = 0.80
    VAL_RATIO   = 0.10
    TEST_RATIO  = 0.10
    SEED        = 42       # kept for reproducibility bookkeeping

    # ── Volume dimensions ──────────────────────────────────────────────
    IMAGE_DEPTH   = 32
    IMAGE_HEIGHT  = 256
    IMAGE_WIDTH   = 256
    IMAGE_CHANNEL = 3      # [ADC | DWI | Mismatch(causal)]
    NUM_CLASSES   = 1

    # ── Multi-resolution patch sampling ───────────────────────────────
    PATCH_SIZE           = (32, 128, 128)
    PATCH_SIZE_SMALL     = (32,  64,  64)
    MULTI_RES_SMALL_PROB = 0.2
    POS_RATIO            = 0.7
    N_PATCHES            = 10

    # ── Val patched evaluation ─────────────────────────────────────────
    VAL_POS_RATIO = 0.0    # fully random → fair loss estimate
    VAL_N_PATCHES = 10

    # ── Size-stratified weighted sampler ──────────────────────────────
    USE_WEIGHTED_SAMPLER = True
    LESION_WEIGHT_TINY   = 5.0   # < 500 vox
    LESION_WEIGHT_SMALL  = 3.0   # 500–5 000 vox
    LESION_WEIGHT_LARGE  = 2.0   # > 5 000 vox

    # ── Model architecture ─────────────────────────────────────────────
    MODEL_NAME           = "AttentionUNet3D"
    BASE_FILTERS         = 32
    DROPOUT              = 0.20
    USE_DEEP_SUPERVISION = False

    # ── Normalisation ─────────────────────────────────────────────────
    NORM_LO_PCT = 1
    NORM_HI_PCT = 99

    # ── Loss hyperparameters — consistent across ALL runs ─────────────
    # Size penalty
    SIZE_TAU   = 600.0   # characteristic decay scale (vox)
    DICE_SMOOTH = 1e-5
    BLOB_SMOOTH = 1e-5   # kept for any future blob-loss reintroduction

    # Tversky (α=FP weight, β=FN weight — β > α for recall-biased training)
    TVERSKY_ALPHA = 0.3
    TVERSKY_BETA  = 0.7

    # Focal (γ=focusing exponent, α_f=foreground class weight)
    FOCAL_GAMMA = 2.0
    FOCAL_ALPHA = 0.25

    # ── Optimiser ──────────────────────────────────────────────────────
    OPTIMIZER     = "adamw"
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY  = 1e-4
    GRADIENT_CLIP = 1.0

    # ── LR scheduler ──────────────────────────────────────────────────
    LR_SCHEDULER              = "onecycle"
    ONECYCLE_PCT_START        = 0.2
    ONECYCLE_DIV_FACTOR       = 25
    ONECYCLE_FINAL_DIV_FACTOR = 1000

    # ── Early stopping ─────────────────────────────────────────────────
    EARLY_STOPPING           = True
    EARLY_STOPPING_PATIENCE  = 40
    EARLY_STOPPING_MIN_DELTA = 0.0003
    EMA_DECAY                = 0.9    # for EMA val score used in model selection

    # ── Composite val score: Dice − w·missed_rate ─────────────────────
    MISSED_PENALTY_WEIGHT    = 0.3
    MISSED_OVERLAP_THRESHOLD = 0.1
    MIN_GT_CC_SIZE           = 10     # ignore GT CCs smaller than this

    # ── Augmentation ──────────────────────────────────────────────────
    AUGMENT            = True
    AUG_FLIP_PROB      = 0.5
    AUG_INTENSITY_PROB = 0.4
    AUG_NOISE_PROB     = 0.4
    AUG_GAMMA_PROB     = 0.3
    AUG_CUTOUT_PROB    = 0.2
    AUG_ELASTIC_PROB   = 0.15

    # ── Inference / post-processing ────────────────────────────────────
    USE_TTA              = True
    MIN_CC_SIZE          = 5
    INFERENCE_OVERLAP    = 0.75
    INFERENCE_THRESHOLDS = [0.5]

    # ── Mixed precision ────────────────────────────────────────────────
    USE_AMP = True

    # ── Training loop ─────────────────────────────────────────────────
    BATCH_SIZE       = 18
    NUM_WORKERS      = 24
    EPOCHS           = 400
    SAVE_CHECKPOINTS = True
    SAVE_EVERY       = 25

    # ── GPU IDs (overridden by CLI args at runtime) ────────────────────
    TRAIN_GPU_ID = TRAIN_GPU_ID
    INFER_GPU_ID = INFER_GPU_ID
    INFER_GPU_FB = INFER_GPU_FB

    # ── Placeholders injected by set_fold_output_dir() ────────────────
    LOSS_COMBO = "D"        # set by CLI arg --loss
    MODEL_ID   = 1          # set by COMBO_TO_ID lookup
    FOLD       = 0          # set at runtime by training loop
    OUTPUT_DIR = str(PROJECT_ROOT / "log_ablation" / "D" / "fold00")


# ══════════════════════════════════════════════════════════════════════
# SECTION 5: HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════

def get_base_config() -> BaseAblationConfig:
    """Return a fresh BaseAblationConfig instance."""
    return BaseAblationConfig()


def set_fold_output_dir(config: BaseAblationConfig, fold: int) -> None:
    """
    Inject fold index into config.OUTPUT_DIR and config.FOLD.
    Called by train_ablation_kfold.py before each training run.

    Output pattern:
        <OUTPUT_BASE>/<LOSS_COMBO>/fold{k:02d}/
    e.g. /home/mjoshi/…/log_ablation/D+T/fold03/
    """
    config.FOLD       = fold
    config.OUTPUT_DIR = str(
        Path(config.OUTPUT_BASE)
        / config.LOSS_COMBO
        / f"fold{fold:02d}"
    )


def set_loss_combo(config: BaseAblationConfig, combo: str) -> None:
    """
    Inject loss combo into config.LOSS_COMBO and config.MODEL_ID.
    Called once per training script invocation after parsing --loss arg.
    """
    if combo not in LOSS_COMBINATIONS:
        raise ValueError(
            f"Unknown --loss '{combo}'. "
            f"Choose from: {VALID_COMBOS}"
        )
    config.LOSS_COMBO = combo
    config.MODEL_ID   = COMBO_TO_ID[combo]


# ── Console printing ───────────────────────────────────────────────────

def print_ablation_config(
    cfg: BaseAblationConfig,
    fold: int,
    n_train: int, n_val: int, n_test: int,
    test_chunk_idx: int, val_chunk_idx: int,
    train_chunk_idxs: list[int],
):
    w = 76
    combo   = cfg.LOSS_COMBO
    weights = LOSS_COMBINATIONS[combo]
    w_str   = "  ".join(f"{k}×{v:.2f}" for k, v in weights.items())

    print(f"\n{'='*w}")
    print(f"  ABLATION K-FOLD — Fold {fold:02d}/{N_FOLDS-1}"
          f"  |  Loss: {combo}  (ID={cfg.MODEL_ID})")
    print(f"{'='*w}")
    print(f"  Loss weights     : {w_str}")
    print(f"  Dataset CSV      : {cfg.DATASET_CSV}")
    print(f"  Output Dir       : {cfg.OUTPUT_DIR}")
    print(f"  Fold layout      : test=chunk[{test_chunk_idx:02d}]"
          f"  val=chunk[{val_chunk_idx:02d}]"
          f"  train={train_chunk_idxs}")
    print(f"  Split sizes      : train={n_train}  val={n_val}  test={n_test}")
    print(f"  Channels (3)     : ADC | DWI | Mismatch[causal]")
    print(f"  Patch large      : {cfg.PATCH_SIZE}  pos={cfg.POS_RATIO}"
          f"  n_patches={cfg.N_PATCHES}")
    print(f"  Patch small      : {cfg.PATCH_SIZE_SMALL}  pos=1.0"
          f"  prob={cfg.MULTI_RES_SMALL_PROB}")
    print(f"  Val patches      : pos={cfg.VAL_POS_RATIO}"
          f"  n_patches={cfg.VAL_N_PATCHES}")
    print(f"  Sampler weights  : tiny={cfg.LESION_WEIGHT_TINY}×"
          f"  small={cfg.LESION_WEIGHT_SMALL}×"
          f"  large={cfg.LESION_WEIGHT_LARGE}×")
    print(f"  Model            : {cfg.MODEL_NAME}"
          f"  filters={cfg.BASE_FILTERS}"
          f"  dropout={cfg.DROPOUT}")
    print(f"  Loss hyperparams : τ_s={cfg.SIZE_TAU}"
          f"  α_T={cfg.TVERSKY_ALPHA}  β_T={cfg.TVERSKY_BETA}"
          f"  γ_F={cfg.FOCAL_GAMMA}  α_F={cfg.FOCAL_ALPHA}")
    print(f"  Batch / Epochs   : {cfg.BATCH_SIZE} / {cfg.EPOCHS}"
          f"  workers={cfg.NUM_WORKERS}")
    print(f"  Optimiser        : {cfg.OPTIMIZER}"
          f"  lr={cfg.LEARNING_RATE}"
          f"  wd={cfg.WEIGHT_DECAY}")
    print(f"  Scheduler        : {cfg.LR_SCHEDULER}"
          f"  pct_start={cfg.ONECYCLE_PCT_START}")
    print(f"  AMP / TTA        : {cfg.USE_AMP} / {cfg.USE_TTA}")
    print(f"  EarlyStop        : patience={cfg.EARLY_STOPPING_PATIENCE}"
          f"  min_delta={cfg.EARLY_STOPPING_MIN_DELTA}"
          f"  EMA={cfg.EMA_DECAY}")
    print(f"  Val score        : Dice − {cfg.MISSED_PENALTY_WEIGHT}×missed_rate"
          f"  (EMA-smoothed for model selection)")
    print(f"  GPU train/infer  : {cfg.TRAIN_GPU_ID} / {cfg.INFER_GPU_ID}"
          f"  (fb={cfg.INFER_GPU_FB})")
    print(f"{'='*w}")
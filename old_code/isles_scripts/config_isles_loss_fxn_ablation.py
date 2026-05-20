"""
config_isles_loss_fxn_ablation.py
=================================
Single-split ISLES-2022 loss-function ablation config.

This mirrors the proprietary loss-ablation setup, but changes the data source
from NumPy arrays to ISLES-2022 NIfTI files and restricts the ablation to the
four requested combinations:

  FSD = Focal + continuous Size penalty + Dice
  DTS = Dice + Tversky + continuous Size penalty
  DTF = Dice + Tversky + Focal
  TFS = Tversky + Focal + continuous Size penalty
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_ROOT = Path("/home/mohit_joshi/Desktop")
ISLES_ROOT = PROJECT_ROOT / "ISLES-2022"
TRAIN_GPU_ID = "0"
INFER_GPU_ID = "0"
INFER_GPU_FB = "0"


# =============================================================================
# Losses: same mathematical definitions and weights as the existing ablation.
# =============================================================================

class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred_logits: torch.Tensor, binary_mask: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(pred_logits)
        inter = (p * binary_mask).sum(dim=(2, 3, 4))
        union = p.sum(dim=(2, 3, 4)) + binary_mask.sum(dim=(2, 3, 4))
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class TverskyLoss(nn.Module):
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1e-5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred_logits: torch.Tensor, binary_mask: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(pred_logits)
        tp = (p * binary_mask).sum(dim=(2, 3, 4))
        fp = (p * (1.0 - binary_mask)).sum(dim=(2, 3, 4))
        fn = ((1.0 - p) * binary_mask).sum(dim=(2, 3, 4))
        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        return 1.0 - tversky.mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred_logits: torch.Tensor, binary_mask: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(pred_logits)
        p = torch.clamp(p, 1e-6, 1.0 - 1e-6)
        pt = torch.where(binary_mask == 1, p, 1.0 - p)
        alpha_t = torch.where(
            binary_mask == 1,
            torch.full_like(p, self.alpha),
            torch.full_like(p, 1.0 - self.alpha),
        )
        focal_w = alpha_t * (1.0 - pt) ** self.gamma
        bce = F.binary_cross_entropy_with_logits(pred_logits, binary_mask, reduction="none")
        return (focal_w * bce).mean()


class ContSizePenaltyLoss(nn.Module):
    def __init__(self, tau: float = 600.0, smooth: float = 1e-5):
        super().__init__()
        self.tau = tau
        self.smooth = smooth

    def forward(self, pred_logits: torch.Tensor, binary_mask: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(pred_logits)
        V_g = binary_mask.sum(dim=(1, 2, 3, 4))
        V_p = p.sum(dim=(1, 2, 3, 4))
        has_lesion = (V_g > 0).float()
        w = torch.exp(-V_g / self.tau)
        rel_error = torch.abs(V_p - V_g) / (V_g + self.smooth)
        per_sample = torch.clamp(w * rel_error, max=10.0) * has_lesion
        return per_sample.sum() / has_lesion.sum().clamp(min=1.0)


class AblationLoss(nn.Module):
    def __init__(self, weights_dict: dict[str, float], config):
        super().__init__()
        self.active_keys = list(weights_dict.keys())
        self.weights = dict(weights_dict)
        modules: dict[str, nn.Module] = {}
        for key in self.active_keys:
            if key == "D":
                modules[key] = DiceLoss(smooth=config.DICE_SMOOTH)
            elif key == "T":
                modules[key] = TverskyLoss(
                    alpha=config.TVERSKY_ALPHA,
                    beta=config.TVERSKY_BETA,
                    smooth=config.DICE_SMOOTH,
                )
            elif key == "F":
                modules[key] = FocalLoss(gamma=config.FOCAL_GAMMA, alpha=config.FOCAL_ALPHA)
            elif key == "S":
                modules[key] = ContSizePenaltyLoss(tau=config.SIZE_TAU, smooth=config.DICE_SMOOTH)
            else:
                raise ValueError(f"Unknown loss component: {key}")
        self.loss_modules = nn.ModuleDict(modules)
        self.last_components: dict[str, float] = {}

    def forward(self, pred_logits: torch.Tensor, binary_mask: torch.Tensor) -> torch.Tensor:
        total = torch.zeros((), device=pred_logits.device)
        self.last_components = {}
        for key in self.active_keys:
            loss_k = self.loss_modules[key](pred_logits, binary_mask)
            total = total + self.weights[key] * loss_k
            self.last_components[key] = float(loss_k.item())
        self.last_components["total"] = float(total.item())
        return total

    def __repr__(self) -> str:
        return "AblationLoss(" + " + ".join(
            f"{k}x{self.weights[k]:.2f}" for k in self.active_keys
        ) + ")"


LOSS_COMBINATIONS: OrderedDict[str, dict[str, float]] = OrderedDict([
    ("FSD", {"F": 1.0, "S": 0.3, "D": 1.0}),
    ("DTS", {"D": 1.0, "T": 1.0, "S": 0.3}),
    ("DTF", {"D": 1.0, "T": 1.0, "F": 1.0}),
    ("TFS", {"T": 1.0, "F": 1.0, "S": 0.3}),
])

LOSS_ALIASES = {
    "FSD": "FSD",
    "F+S+D": "FSD",
    "DTS": "DTS",
    "D+T+S": "DTS",
    "DTF": "DTF",
    "D+T+F": "DTF",
    "TFS": "TFS",
    "T+F+S": "TFS",
}
COMBO_TO_ID = {combo: idx + 1 for idx, combo in enumerate(LOSS_COMBINATIONS)}
VALID_COMBOS = list(LOSS_COMBINATIONS.keys())


def normalize_loss_combo(combo: str) -> str:
    key = combo.strip().upper().replace(" ", "")
    if key not in LOSS_ALIASES:
        raise ValueError(f"Unknown --loss '{combo}'. Choose from: {VALID_COMBOS}")
    return LOSS_ALIASES[key]


def build_ablation_loss(combo: str, config) -> AblationLoss:
    combo = normalize_loss_combo(combo)
    return AblationLoss(LOSS_COMBINATIONS[combo], config)


class BaseISLESAblationConfig:
    DATASET_CSV = str(PROJECT_ROOT / "csvs" / "isles2022_adc_dwi_mask.csv")
    ISLES_ROOT = str(ISLES_ROOT)
    OUTPUT_BASE = str(PROJECT_ROOT / "log_isles2022_ablation")

    TRAIN_RATIO = 0.80
    VAL_RATIO = 0.10
    TEST_RATIO = 0.10
    SEED = 42

    IMAGE_DEPTH = 72
    IMAGE_HEIGHT = 112
    IMAGE_WIDTH = 112
    IMAGE_CHANNEL = 3
    NUM_CLASSES = 1
    CROP_EXTRA_SLICES_FROM = "end"  # "end" drops slice 73; use "start" to drop slice 1

    PATCH_SIZE = (32, 112, 112)
    PATCH_SIZE_SMALL = (32, 64, 64)
    MULTI_RES_SMALL_PROB = 0.2
    POS_RATIO = 0.7
    N_PATCHES = 10
    VAL_POS_RATIO = 0.0
    VAL_N_PATCHES = 10

    USE_WEIGHTED_SAMPLER = True
    LESION_WEIGHT_TINY = 5.0
    LESION_WEIGHT_SMALL = 3.0
    LESION_WEIGHT_LARGE = 2.0

    MODEL_NAME = "AttentionUNet3D"
    BASE_FILTERS = 32
    DROPOUT = 0.20
    USE_DEEP_SUPERVISION = False

    NORM_LO_PCT = 1
    NORM_HI_PCT = 99

    SIZE_TAU = 600.0
    DICE_SMOOTH = 1e-5
    BLOB_SMOOTH = 1e-5
    TVERSKY_ALPHA = 0.3
    TVERSKY_BETA = 0.7
    FOCAL_GAMMA = 2.0
    FOCAL_ALPHA = 0.25

    OPTIMIZER = "adamw"
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY = 1e-4
    GRADIENT_CLIP = 1.0

    LR_SCHEDULER = "onecycle"
    ONECYCLE_PCT_START = 0.2
    ONECYCLE_DIV_FACTOR = 25
    ONECYCLE_FINAL_DIV_FACTOR = 1000

    EARLY_STOPPING = True
    EARLY_STOPPING_PATIENCE = 40
    EARLY_STOPPING_MIN_DELTA = 0.0003
    EMA_DECAY = 0.9

    MISSED_PENALTY_WEIGHT = 0.3
    MISSED_OVERLAP_THRESHOLD = 0.1
    MIN_GT_CC_SIZE = 10

    AUGMENT = True
    AUG_FLIP_PROB = 0.5
    AUG_INTENSITY_PROB = 0.4
    AUG_NOISE_PROB = 0.4
    AUG_GAMMA_PROB = 0.3
    AUG_CUTOUT_PROB = 0.2
    AUG_ELASTIC_PROB = 0.15

    USE_TTA = True
    MIN_CC_SIZE = 5
    INFERENCE_OVERLAP = 0.75
    INFERENCE_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]

    USE_AMP = True
    BATCH_SIZE = 18
    NUM_WORKERS = 16
    EPOCHS = 400
    SAVE_CHECKPOINTS = True
    SAVE_EVERY = 25

    TRAIN_GPU_ID = TRAIN_GPU_ID
    INFER_GPU_ID = INFER_GPU_ID
    INFER_GPU_FB = INFER_GPU_FB

    LOSS_COMBO = "FSD"
    MODEL_ID = 1
    OUTPUT_DIR = str(PROJECT_ROOT / "log_isles2022_ablation" / "FSD")

    @property
    def TARGET_SHAPE_DHW(self) -> tuple[int, int, int]:
        return (self.IMAGE_DEPTH, self.IMAGE_HEIGHT, self.IMAGE_WIDTH)


def get_base_config() -> BaseISLESAblationConfig:
    return BaseISLESAblationConfig()


def set_loss_combo(config: BaseISLESAblationConfig, combo: str) -> None:
    combo = normalize_loss_combo(combo)
    config.LOSS_COMBO = combo
    config.MODEL_ID = COMBO_TO_ID[combo]
    config.OUTPUT_DIR = str(Path(config.OUTPUT_BASE) / combo)


def print_isles_config(cfg: BaseISLESAblationConfig, n_train: int, n_val: int, n_test: int) -> None:
    weights = LOSS_COMBINATIONS[cfg.LOSS_COMBO]
    w_str = "  ".join(f"{k}x{v:.2f}" for k, v in weights.items())
    w = 78
    print(f"\n{'=' * w}")
    print(f"  ISLES-2022 LOSS ABLATION | Loss: {cfg.LOSS_COMBO} (ID={cfg.MODEL_ID})")
    print(f"{'=' * w}")
    print(f"  Loss weights     : {w_str}")
    print(f"  ISLES root       : {cfg.ISLES_ROOT}")
    print(f"  Dataset CSV      : {cfg.DATASET_CSV}")
    print(f"  Output dir       : {cfg.OUTPUT_DIR}")
    print(f"  Split sizes      : train={n_train}  val={n_val}  test={n_test}")
    print(f"  Tensor shape     : (D,H,W)=({cfg.IMAGE_DEPTH},{cfg.IMAGE_HEIGHT},{cfg.IMAGE_WIDTH})")
    print(f"  Channels         : ADC | DWI | Mismatch[causal]")
    print(f"  Patches          : large={cfg.PATCH_SIZE}  small={cfg.PATCH_SIZE_SMALL}")
    print(f"  Batch / Epochs   : {cfg.BATCH_SIZE} / {cfg.EPOCHS}  workers={cfg.NUM_WORKERS}")
    print(f"  Model            : {cfg.MODEL_NAME}  filters={cfg.BASE_FILTERS}  dropout={cfg.DROPOUT}")
    print(f"  Optimiser        : {cfg.OPTIMIZER}  lr={cfg.LEARNING_RATE}  wd={cfg.WEIGHT_DECAY}")
    print(f"  EarlyStop        : patience={cfg.EARLY_STOPPING_PATIENCE}  EMA={cfg.EMA_DECAY}")
    print(f"  GPU train/infer  : {cfg.TRAIN_GPU_ID} / {cfg.INFER_GPU_ID} (fb={cfg.INFER_GPU_FB})")
    print(f"{'=' * w}")

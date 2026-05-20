"""
Shared configuration dataclasses for reproducible training.

Set ``STROKE_PROJECT_ROOT`` in the environment to override the default data root.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence


def project_root() -> Path:
    return Path(os.environ.get("STROKE_PROJECT_ROOT", "/home/mohit_joshi/Desktop"))


@dataclass
class DataConfig:
    """Dataset paths, tensor geometry, and patch sampling."""

    dataset: Literal["proprietary", "isles"] = "proprietary"
    dataset_csv: str = ""
    isles_root: str = ""
    crop_extra_slices_from: Literal["start", "end", "center"] = "end"

    image_depth: int = 32
    image_height: int = 256
    image_width: int = 256
    image_channels: int = 3
    num_classes: int = 1

    patch_size: tuple[int, int, int] = (32, 128, 128)
    patch_size_small: tuple[int, int, int] = (32, 64, 64)
    multi_res_small_prob: float = 0.2
    pos_ratio: float = 0.7
    n_patches: int = 10
    val_pos_ratio: float = 0.0
    val_n_patches: int = 10

    norm_lo_pct: int = 1
    norm_hi_pct: int = 99

    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    seed: int = 42

    use_weighted_sampler: bool = True
    lesion_weight_tiny: float = 5.0
    lesion_weight_small: float = 3.0
    lesion_weight_large: float = 2.0

    @property
    def target_shape_dhw(self) -> tuple[int, int, int]:
        return (self.image_depth, self.image_height, self.image_width)


@dataclass
class ModelConfig:
    name: str = "AttentionUNet3D"
    base_filters: int = 32
    dropout: float = 0.20


@dataclass
class TrainConfig:
    """Optimizer, scheduler, early stopping, and I/O."""

    output_dir: str = ""
    experiment_name: str = "stroke_seg"
    model_id: int = 1

    batch_size: int = 18
    num_workers: int = 16
    max_epochs: int = 400
    use_amp: bool = True

    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    onecycle_pct_start: float = 0.2
    onecycle_div_factor: float = 25.0
    onecycle_final_div_factor: float = 1000.0

    early_stopping: bool = True
    early_stopping_patience: int = 50
    early_stopping_min_delta: float = 0.0003
    ema_decay: float = 0.9

    missed_penalty_weight: float = 0.3
    missed_overlap_threshold: float = 0.1
    min_gt_cc_size: int = 10

    augment: bool = True
    aug_flip_prob: float = 0.5
    aug_intensity_prob: float = 0.4
    aug_noise_prob: float = 0.4
    aug_gamma_prob: float = 0.3
    aug_cutout_prob: float = 0.2
    aug_elastic_prob: float = 0.15

    save_every_n_epochs: int = 25
    precision: str = "16-mixed"

    # Loss (sweep)
    dice_weight: float = 1.0
    blob_weight: float = 0.5
    size_weight: float = 0.2
    size_threshold: int = 200
    dice_smooth: float = 1e-5
    blob_smooth: float = 1e-5

    # Loss (ablation)
    loss_mode: Literal["sweep", "ablation"] = "sweep"
    loss_combo: str = "FSD"
    size_tau: float = 600.0
    tversky_alpha: float = 0.3
    tversky_beta: float = 0.7
    focal_gamma: float = 2.0
    focal_alpha: float = 0.25

    # K-fold (proprietary ablation only)
    n_folds: int = 10
    fold_index: int | None = None
    use_shuffle: bool = False

    # Inference defaults stored in checkpoints
    use_tta: bool = True
    min_cc_size: int = 5
    inference_overlap: float = 0.75
    inference_thresholds: Sequence[float] = field(
        default_factory=lambda: [0.3, 0.4, 0.5, 0.6, 0.7]
    )

    train_gpu_id: str = "0"
    infer_gpu_id: str = "0"
    infer_gpu_fallback: str = "0"

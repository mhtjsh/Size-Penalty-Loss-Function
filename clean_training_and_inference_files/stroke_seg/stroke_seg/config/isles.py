"""ISLES-2022 NIfTI dataset configuration."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from stroke_seg.config.base import DataConfig, ModelConfig, TrainConfig, project_root

ISLES_LOSS_COMBINATIONS: OrderedDict[str, dict[str, float]] = OrderedDict([
    ("FSD", {"F": 1.0, "S": 0.3, "D": 1.0}),
    ("DTS", {"D": 1.0, "T": 1.0, "S": 0.3}),
    ("DTF", {"D": 1.0, "T": 1.0, "F": 1.0}),
    ("TFS", {"T": 1.0, "F": 1.0, "S": 0.3}),
])

ISLES_LOSS_ALIASES = {
    "FSD": "FSD", "F+S+D": "FSD",
    "DTS": "DTS", "D+T+S": "DTS",
    "DTF": "DTF", "D+T+F": "DTF",
    "TFS": "TFS", "T+F+S": "TFS",
}


def normalize_isles_loss_combo(combo: str) -> str:
    key = combo.strip().upper().replace(" ", "")
    if key not in ISLES_LOSS_ALIASES:
        raise ValueError(f"Unknown --loss '{combo}'. Choose from: {list(ISLES_LOSS_COMBINATIONS)}")
    return ISLES_LOSS_ALIASES[key]


@dataclass
class ISLESAblationConfig:
    """Single-split ISLES-2022 loss ablation (FSD, DTS, DTF, TFS)."""

    data: DataConfig = field(default_factory=lambda: DataConfig(
        dataset="isles",
        dataset_csv=str(project_root() / "csvs" / "isles2022_adc_dwi_mask.csv"),
        isles_root=str(project_root() / "ISLES-2022"),
        image_depth=72,
        image_height=112,
        image_width=112,
        patch_size=(32, 112, 112),
        patch_size_small=(32, 64, 64),
        crop_extra_slices_from="end",
    ))
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=lambda: TrainConfig(
        loss_mode="ablation",
        loss_combo="FSD",
        output_dir=str(project_root() / "log_isles2022_ablation" / "FSD"),
        early_stopping_patience=40,
        size_tau=600.0,
    ))

    output_base: str = field(
        default_factory=lambda: str(project_root() / "log_isles2022_ablation")
    )

    def set_loss_combo(self, combo: str) -> None:
        combo = normalize_isles_loss_combo(combo)
        self.train.loss_combo = combo
        combo_ids = {c: i + 1 for i, c in enumerate(ISLES_LOSS_COMBINATIONS)}
        self.train.model_id = combo_ids[combo]
        self.train.output_dir = str(Path(self.output_base) / combo)

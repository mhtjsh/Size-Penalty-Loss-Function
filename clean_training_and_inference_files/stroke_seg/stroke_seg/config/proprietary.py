"""Proprietary / BVP NumPy volume dataset configuration."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from stroke_seg.config.base import DataConfig, ModelConfig, TrainConfig, project_root

PROPRIETARY_LOSS_COMBINATIONS: OrderedDict[str, dict[str, float]] = OrderedDict([
    ("D", {"D": 1.0}),
    ("T", {"T": 1.0}),
    ("F", {"F": 1.0}),
    ("S", {"S": 1.0}),
    ("D+T", {"D": 1.0, "T": 1.0}),
    ("T+F", {"T": 1.0, "F": 1.0}),
    ("F+S", {"F": 1.0, "S": 0.3}),
    ("S+D", {"S": 0.3, "D": 1.0}),
    ("F+D", {"F": 1.0, "D": 1.0}),
    ("S+T", {"S": 0.3, "T": 1.0}),
    ("D+T+F", {"D": 1.0, "T": 1.0, "F": 1.0}),
    ("T+F+S", {"T": 1.0, "F": 1.0, "S": 0.3}),
    ("F+S+D", {"F": 1.0, "S": 0.3, "D": 1.0}),
    ("D+T+S", {"D": 1.0, "T": 1.0, "S": 0.3}),
])

LOSS_ALIASES = {
    "D": "D", "T": "T", "F": "F", "S": "S",
    "D+T": "D+T", "T+F": "T+F", "F+S": "F+S", "S+D": "S+D",
    "F+D": "F+D", "S+T": "S+T",
    "D+T+F": "D+T+F", "T+F+S": "T+F+S", "F+S+D": "F+S+D", "D+T+S": "D+T+S",
}


def normalize_loss_combo(combo: str) -> str:
    key = combo.strip().upper().replace(" ", "")
    if key not in LOSS_ALIASES:
        raise ValueError(f"Unknown loss combo '{combo}'. Choose from: {list(LOSS_ALIASES)}")
    return LOSS_ALIASES[key]


@dataclass
class ProprietarySweepConfig:
    """Size-penalty threshold sweep (5 models, single 80/10/10 split)."""

    data: DataConfig = field(default_factory=lambda: DataConfig(
        dataset="proprietary",
        dataset_csv=str(project_root() / "csvs" / "dataset_adc_dwi.csv"),
        image_depth=32,
        image_height=256,
        image_width=256,
        patch_size=(32, 128, 128),
        patch_size_small=(32, 64, 64),
    ))
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=lambda: TrainConfig(
        loss_mode="sweep",
        output_dir=str(project_root() / "log_change1" / "sweep_v4" / "model1_ts200"),
        early_stopping_patience=50,
        size_threshold=200,
    ))

    model_id: int = 1
    model_name: str = "AttentionUNet3D_ts200"

    def apply_model_id(self, model_id: int) -> None:
        thresholds = {1: 200, 2: 300, 3: 400, 4: 500, 5: 600}
        if model_id not in thresholds:
            raise ValueError("model_id must be 1–5")
        ts = thresholds[model_id]
        self.model_id = model_id
        self.model_name = f"AttentionUNet3D_ts{ts}"
        self.train.model_id = model_id
        self.train.size_threshold = ts
        self.train.output_dir = str(
            project_root() / "log_change1" / "sweep_v4" / f"model{model_id}_ts{ts}"
        )


@dataclass
class ProprietaryAblationConfig:
    """10-fold loss-function ablation on proprietary NumPy volumes."""

    data: DataConfig = field(default_factory=lambda: DataConfig(
        dataset="proprietary",
        dataset_csv=str(project_root() / "csvs" / "dataset_adc_dwi.csv"),
        image_depth=32,
        image_height=256,
        image_width=256,
        patch_size=(32, 128, 128),
        patch_size_small=(32, 64, 64),
    ))
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=lambda: TrainConfig(
        loss_mode="ablation",
        loss_combo="D",
        output_dir=str(project_root() / "log_ablation" / "D" / "fold00"),
        early_stopping_patience=40,
        size_tau=600.0,
        n_folds=10,
    ))

    output_base: str = field(
        default_factory=lambda: str(project_root() / "log_ablation")
    )

    def set_loss_combo(self, combo: str) -> None:
        combo = normalize_loss_combo(combo)
        self.train.loss_combo = combo
        fold = self.train.fold_index if self.train.fold_index is not None else 0
        self.train.output_dir = str(Path(self.output_base) / combo / f"fold{fold:02d}")

    def set_fold(self, fold: int) -> None:
        self.train.fold_index = fold
        combo = self.train.loss_combo
        self.train.output_dir = str(Path(self.output_base) / combo / f"fold{fold:02d}")


SWEEP_ORDER = [3, 4, 5, 1, 2]


def get_sweep_configs() -> list[ProprietarySweepConfig]:
    configs = []
    for mid in SWEEP_ORDER:
        cfg = ProprietarySweepConfig()
        cfg.apply_model_id(mid)
        configs.append(cfg)
    return configs

"""Adapter so legacy dataset code can read unified dataclass fields."""

from __future__ import annotations

from dataclasses import dataclass

from stroke_seg.config.base import DataConfig, TrainConfig


@dataclass
class DatasetRuntimeConfig:
    """Flattened view of DataConfig + TrainConfig for dataset/augmentation."""

    norm_lo_pct: int
    norm_hi_pct: int
    patch_size: tuple[int, int, int]
    patch_size_small: tuple[int, int, int]
    pos_ratio: float
    n_patches: int
    val_pos_ratio: float
    val_n_patches: int
    multi_res_small_prob: float
    image_depth: int
    image_height: int
    image_width: int
    use_weighted_sampler: bool
    lesion_weight_tiny: float
    lesion_weight_small: float
    lesion_weight_large: float
    batch_size: int
    num_workers: int
    crop_extra_slices_from: str = "end"

    aug_flip_prob: float = 0.5
    aug_intensity_prob: float = 0.4
    aug_noise_prob: float = 0.4
    aug_gamma_prob: float = 0.3
    aug_cutout_prob: float = 0.2
    aug_elastic_prob: float = 0.15

    @property
    def target_shape_dhw(self) -> tuple[int, int, int]:
        return (self.image_depth, self.image_height, self.image_width)

    @classmethod
    def from_configs(cls, data: DataConfig, train: TrainConfig) -> DatasetRuntimeConfig:
        return cls(
            norm_lo_pct=data.norm_lo_pct,
            norm_hi_pct=data.norm_hi_pct,
            patch_size=data.patch_size,
            patch_size_small=data.patch_size_small,
            pos_ratio=data.pos_ratio,
            n_patches=data.n_patches,
            val_pos_ratio=data.val_pos_ratio,
            val_n_patches=data.val_n_patches,
            multi_res_small_prob=data.multi_res_small_prob,
            image_depth=data.image_depth,
            image_height=data.image_height,
            image_width=data.image_width,
            use_weighted_sampler=data.use_weighted_sampler,
            lesion_weight_tiny=data.lesion_weight_tiny,
            lesion_weight_small=data.lesion_weight_small,
            lesion_weight_large=data.lesion_weight_large,
            batch_size=train.batch_size,
            num_workers=train.num_workers,
            crop_extra_slices_from=data.crop_extra_slices_from,
            aug_flip_prob=train.aug_flip_prob,
            aug_intensity_prob=train.aug_intensity_prob,
            aug_noise_prob=train.aug_noise_prob,
            aug_gamma_prob=train.aug_gamma_prob,
            aug_cutout_prob=train.aug_cutout_prob,
            aug_elastic_prob=train.aug_elastic_prob,
        )

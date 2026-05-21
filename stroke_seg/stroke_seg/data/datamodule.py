"""PyTorch Lightning DataModule for stroke segmentation."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from stroke_seg.config.base import DataConfig, TrainConfig
from stroke_seg.data.config_adapter import DatasetRuntimeConfig
from stroke_seg.data.datasets import (
    ISLESTriModalDataset,
    TriModalDataset,
    build_isles_size_stratified_sampler,
    build_size_stratified_sampler,
    make_eval_loader,
    make_train_loaders,
    make_val_patch_loader,
)
from stroke_seg.data.multires_loader import MultiResolutionTrainLoader
from stroke_seg.data.splits import build_isles_manifest, get_fold_dataframes, split_dataset


def _num_workers(n: int) -> int:
    return 0 if sys.platform == "win32" else n


class StrokeDataModule(pl.LightningDataModule):
    def __init__(
        self,
        data: DataConfig,
        train: TrainConfig,
        *,
        fold_index: int | None = None,
        refresh_isles_manifest: bool = False,
    ):
        super().__init__()
        self.data = data
        self.train_cfg = train
        self.runtime = DatasetRuntimeConfig.from_configs(data, train)
        self.fold_index = fold_index
        self.refresh_isles_manifest = refresh_isles_manifest

        self.train_paths: tuple[list[str], list[str], list[str]] = ([], [], [])
        self.val_paths: tuple[list[str], list[str], list[str]] = ([], [], [])
        self.test_paths: tuple[list[str], list[str], list[str]] = ([], [], [])

    @property
    def use_isles(self) -> bool:
        return self.data.dataset == "isles"

    def prepare_data(self) -> None:
        if self.use_isles:
            build_isles_manifest(
                self.data.isles_root,
                self.data.dataset_csv,
                refresh=self.refresh_isles_manifest,
            )

    def setup(self, stage: str | None = None) -> None:
        df = pd.read_csv(self.data.dataset_csv)

        if self.fold_index is not None:
            train_df, val_df, test_df = get_fold_dataframes(
                df, self.fold_index, self.train_cfg.n_folds
            )
            out_dir = Path(self.train_cfg.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            combined = pd.concat(
                [
                    train_df.assign(split="train"),
                    val_df.assign(split="val"),
                    test_df.assign(split="test"),
                ],
                ignore_index=True,
            )
            combined.to_csv(out_dir / f"split_ablation_fold{self.fold_index:02d}.csv", index=False)
        else:
            subs = split_dataset(
                self.data.dataset_csv,
                self.data,
                output_dir=self.train_cfg.output_dir or None,
            )
            train_df = pd.DataFrame({"adc": subs["train"][0], "dwi": subs["train"][1], "mask": subs["train"][2]})
            val_df = pd.DataFrame({"adc": subs["val"][0], "dwi": subs["val"][1], "mask": subs["mask"][2] if False else subs["val"][2]})
            val_df = pd.DataFrame({"adc": subs["val"][0], "dwi": subs["val"][1], "mask": subs["val"][2]})
            test_df = pd.DataFrame({"adc": subs["test"][0], "dwi": subs["test"][1], "mask": subs["test"][2]})

        self.train_paths = (
            train_df["adc"].tolist(),
            train_df["dwi"].tolist(),
            train_df["mask"].tolist(),
        )
        self.val_paths = (
            val_df["adc"].tolist(),
            val_df["dwi"].tolist(),
            val_df["mask"].tolist(),
        )
        self.test_paths = (
            test_df["adc"].tolist(),
            test_df["dwi"].tolist(),
            test_df["mask"].tolist(),
        )

    def _make_loader(
        self,
        paths: tuple[list[str], list[str], list[str]],
        *,
        augment: bool,
        patch_size: tuple[int, int, int],
        pos_ratio: float,
        n_patches: int,
        batch_size: int | None = None,
        shuffle: bool = True,
        use_sampler: bool = False,
    ) -> DataLoader:
        adcs, dwis, masks = paths
        dataset_cls = ISLESTriModalDataset if self.use_isles else TriModalDataset
        dataset = dataset_cls(
            adcs, dwis, masks,
            augment=augment,
            config=self.runtime,
            patch_size=patch_size,
            pos_ratio=pos_ratio,
            n_patches=n_patches,
        )
        sampler = None
        if augment and use_sampler and self.runtime.use_weighted_sampler:
            if self.use_isles:
                sampler = build_isles_size_stratified_sampler(masks, self.runtime, n_patches)
            else:
                sampler = build_size_stratified_sampler(masks, self.runtime, n_patches)
            shuffle = False

        nw = _num_workers(self.runtime.num_workers)
        return DataLoader(
            dataset,
            batch_size=batch_size or self.runtime.batch_size,
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            num_workers=nw,
            pin_memory=True,
            drop_last=augment,
            persistent_workers=(nw > 0),
        )

    def train_dataloader(self) -> MultiResolutionTrainLoader:
        if self.use_isles:
            large = self._make_loader(
                self.train_paths,
                augment=True,
                patch_size=self.runtime.patch_size,
                pos_ratio=self.runtime.pos_ratio,
                n_patches=self.runtime.n_patches,
                use_sampler=True,
            )
            small = (
                self._make_loader(
                    self.train_paths,
                    augment=True,
                    patch_size=self.runtime.patch_size_small,
                    pos_ratio=1.0,
                    n_patches=self.runtime.n_patches,
                    use_sampler=True,
                )
                if self.runtime.multi_res_small_prob > 0
                else None
            )
        else:
            large, small = make_train_loaders(*self.train_paths, self.runtime)
        return MultiResolutionTrainLoader(large, small, self.runtime.multi_res_small_prob)

    def val_dataloader(self) -> list[DataLoader]:
        if self.use_isles:
            patch = self._make_loader(
                self.val_paths,
                augment=False,
                patch_size=self.runtime.patch_size,
                pos_ratio=self.runtime.val_pos_ratio,
                n_patches=self.runtime.val_n_patches,
                batch_size=self.runtime.batch_size,
                shuffle=False,
                use_sampler=False,
            )
            full = self._make_loader(
                self.val_paths,
                augment=False,
                patch_size=self.runtime.target_shape_dhw,
                pos_ratio=0.0,
                n_patches=1,
                batch_size=1,
                shuffle=False,
                use_sampler=False,
            )
            return [patch, full]
        return [
            make_val_patch_loader(*self.val_paths, self.runtime),
            make_eval_loader(*self.val_paths, self.runtime),
        ]

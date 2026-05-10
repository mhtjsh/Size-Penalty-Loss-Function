"""
train_isles_loss_fxn_ablation.py
================================
Single 80/10/10 ISLES-2022 run for the requested loss-function ablation.

Allowed --loss values:
  FSD, DTS, DTF, TFS

The training loop, model, augmentation policy, validation score, checkpoint
metadata, and inference spawning follow train_loss_fxn_ablation.py.  The only
data-path change is that this script loads ISLES-2022 NIfTI ADC/DWI/mask files
instead of proprietary NumPy arrays.
"""

from __future__ import annotations

# GPU selection must be parsed before CUDA is initialised.
import argparse
import os
import sys

_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--train_gpu", default=None)
_pre_args, _ = _pre_parser.parse_known_args()
_REQUESTED_TRAIN_GPU = _pre_args.train_gpu or os.environ.get("CUDA_VISIBLE_DEVICES", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = _REQUESTED_TRAIN_GPU

import gc
import json
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from medical_volume_io import load_volume_dhw

# Reuse the exact model and augmentation helpers from the current training code.
from train_stroke_sweep_copy import (
    TriModalDataset as _BaseTriModalDataset,
    build_model,
    dice_score,
    compute_missed_lesion_rate,
    EarlyStopping,
    remove_small_components,
)

# train_stroke_sweep_copy has its own hard-coded CUDA_VISIBLE_DEVICES assignment.
# Re-apply the CLI/env value before this script touches torch.cuda.
os.environ["CUDA_VISIBLE_DEVICES"] = _REQUESTED_TRAIN_GPU

from config_isles_loss_fxn_ablation import (
    LOSS_COMBINATIONS,
    VALID_COMBOS,
    BaseISLESAblationConfig,
    build_ablation_loss,
    get_base_config,
    normalize_loss_combo,
    print_isles_config,
    set_loss_combo,
)


# =============================================================================
# ISLES manifest and split
# =============================================================================

def build_isles_manifest(config: BaseISLESAblationConfig, refresh: bool = False) -> pd.DataFrame:
    csv_path = Path(config.DATASET_CSV)
    if csv_path.exists() and not refresh:
        df = pd.read_csv(str(csv_path))
        if {"subject", "adc", "dwi", "mask"}.issubset(df.columns):
            return df.sort_values("subject").reset_index(drop=True)

    root = Path(config.ISLES_ROOT)
    deriv = root / "derivatives"
    if not root.exists():
        raise FileNotFoundError(f"ISLES root not found: {root}")
    if not deriv.exists():
        raise FileNotFoundError(f"ISLES derivatives folder not found: {deriv}")

    rows = []
    missing = []
    for sub_dir in sorted(root.glob("sub-*")):
        if not sub_dir.is_dir():
            continue
        subject = sub_dir.name
        stem = f"{subject}_ses-0001"
        adc = root / subject / "ses-0001" / "dwi" / f"{stem}_adc.nii.gz"
        dwi = root / subject / "ses-0001" / "dwi" / f"{stem}_dwi.nii.gz"
        mask = deriv / subject / "ses-0001" / f"{stem}_msk.nii.gz"
        if adc.exists() and dwi.exists() and mask.exists():
            rows.append({
                "subject": subject,
                "adc": str(adc.resolve()),
                "dwi": str(dwi.resolve()),
                "mask": str(mask.resolve()),
            })
        else:
            missing.append((subject, adc.exists(), dwi.exists(), mask.exists()))

    if not rows:
        raise RuntimeError(f"No paired ADC/DWI/mask samples found under {root}")

    df = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(csv_path), index=False)
    print(f"  Manifest written: {csv_path} ({len(df)} paired samples)")
    if missing:
        print(f"  Skipped {len(missing)} incomplete subject(s)")
    return df


def make_standard_split(
    df: pd.DataFrame,
    config: BaseISLESAblationConfig,
    output_dir: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    n = len(df)
    rng = np.random.RandomState(config.SEED)
    perm = rng.permutation(n)
    n_train = int(n * config.TRAIN_RATIO)
    n_val = int(n * config.VAL_RATIO)

    split = np.array(["test"] * n, dtype=object)
    split[perm[:n_train]] = "train"
    split[perm[n_train:n_train + n_val]] = "val"

    split_df = df.copy()
    split_df["split"] = split

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_csv = out_dir / "split_info.csv"
    split_df.to_csv(str(split_csv), index=False)

    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    test_df = split_df[split_df["split"] == "test"].reset_index(drop=True)
    return train_df, val_df, test_df, str(split_csv)


def paths_from_df(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    return df["adc"].tolist(), df["dwi"].tolist(), df["mask"].tolist()


# =============================================================================
# Dataset and loader builders
# =============================================================================

class ISLESTriModalDataset(_BaseTriModalDataset):
    """Same ADC/DWI/mismatch dataset policy, with .nii/.nii.gz support."""

    def _target_shape(self) -> tuple[int, int, int] | None:
        if self.config is None:
            return None
        return (self.config.IMAGE_DEPTH, self.config.IMAGE_HEIGHT, self.config.IMAGE_WIDTH)

    def __getitem__(self, idx):
        vol_idx = idx % len(self.adc_paths)
        target_shape = self._target_shape()
        crop_from = getattr(self.config, "CROP_EXTRA_SLICES_FROM", "end")

        adc = load_volume_dhw(
            self.adc_paths[vol_idx],
            target_shape=target_shape,
            crop_from=crop_from,
        )
        dwi = load_volume_dhw(
            self.dwi_paths[vol_idx],
            target_shape=target_shape,
            crop_from=crop_from,
        )
        mask = load_volume_dhw(
            self.mask_paths[vol_idx],
            target_shape=target_shape,
            is_mask=True,
            crop_from=crop_from,
        )

        lo_p = self.config.NORM_LO_PCT if self.config else 1
        hi_p = self.config.NORM_HI_PCT if self.config else 99
        adc = self._normalize_to_unit(adc, lo_p, hi_p)
        dwi = self._normalize_to_unit(dwi, lo_p, hi_p)

        if self.augment:
            adc, dwi, mask = self._augment(adc, dwi, mask)

        adc_p, dwi_p, msk_p = self._extract_patch(adc, dwi, mask)

        adc_p = np.clip(adc_p, 0.0, 1.0)
        dwi_p = np.clip(dwi_p, 0.0, 1.0)
        mismatch_p = np.clip(dwi_p * (1.0 - adc_p), 0.0, 1.0).astype(np.float32)
        image = np.stack([adc_p, dwi_p, mismatch_p], axis=0).copy()

        return {
            "image": torch.from_numpy(image),
            "label": torch.from_numpy(msk_p[np.newaxis].copy()),
        }


def build_isles_size_stratified_sampler(mask_paths, config, n_patches):
    weights = []
    target_shape = (config.IMAGE_DEPTH, config.IMAGE_HEIGHT, config.IMAGE_WIDTH)
    crop_from = getattr(config, "CROP_EXTRA_SLICES_FROM", "end")
    for mask_path in mask_paths:
        mask = load_volume_dhw(
            mask_path,
            target_shape=target_shape,
            is_mask=True,
            crop_from=crop_from,
        )
        nvox = int(mask.sum())
        if nvox == 0:
            w = 1.0
        elif nvox < 500:
            w = config.LESION_WEIGHT_TINY
        elif nvox < 5000:
            w = config.LESION_WEIGHT_SMALL
        else:
            w = config.LESION_WEIGHT_LARGE
        weights.append(w)

    weights_expanded = weights * n_patches
    return WeightedRandomSampler(
        torch.tensor(weights_expanded, dtype=torch.float),
        num_samples=len(weights_expanded),
        replacement=True,
    )


def _make_loader(
    adc_paths,
    dwi_paths,
    mask_paths,
    config,
    augment,
    patch_size,
    pos_ratio,
    n_patches,
    batch_size=None,
    shuffle=True,
    use_sampler=False,
):
    dataset = ISLESTriModalDataset(
        adc_paths,
        dwi_paths,
        mask_paths,
        augment=augment,
        config=config,
        patch_size=patch_size,
        pos_ratio=pos_ratio,
        n_patches=n_patches,
    )
    sampler = None
    if augment and use_sampler and config.USE_WEIGHTED_SAMPLER:
        sampler = build_isles_size_stratified_sampler(mask_paths, config, n_patches)
        shuffle = False

    nw = 0 if sys.platform == "win32" else config.NUM_WORKERS
    return DataLoader(
        dataset,
        batch_size=batch_size or config.BATCH_SIZE,
        shuffle=(shuffle and sampler is None),
        sampler=sampler,
        num_workers=nw,
        pin_memory=True,
        drop_last=augment,
        persistent_workers=(nw > 0),
    )


def make_train_loaders(adcs, dwis, masks, config):
    large = _make_loader(
        adcs,
        dwis,
        masks,
        config,
        augment=True,
        patch_size=config.PATCH_SIZE,
        pos_ratio=config.POS_RATIO,
        n_patches=config.N_PATCHES,
        use_sampler=True,
    )
    small = None
    if config.MULTI_RES_SMALL_PROB > 0:
        small = _make_loader(
            adcs,
            dwis,
            masks,
            config,
            augment=True,
            patch_size=config.PATCH_SIZE_SMALL,
            pos_ratio=1.0,
            n_patches=config.N_PATCHES,
            use_sampler=True,
        )
    return large, small


def make_val_patch_loader(adcs, dwis, masks, config):
    return _make_loader(
        adcs,
        dwis,
        masks,
        config,
        augment=False,
        patch_size=config.PATCH_SIZE,
        pos_ratio=config.VAL_POS_RATIO,
        n_patches=config.VAL_N_PATCHES,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        use_sampler=False,
    )


def make_eval_loader(adcs, dwis, masks, config):
    return _make_loader(
        adcs,
        dwis,
        masks,
        config,
        augment=False,
        patch_size=(config.IMAGE_DEPTH, config.IMAGE_HEIGHT, config.IMAGE_WIDTH),
        pos_ratio=0.0,
        n_patches=1,
        batch_size=1,
        shuffle=False,
        use_sampler=False,
    )


# =============================================================================
# Trainer
# =============================================================================

class ISLESAblationTrainer:
    def __init__(self, config: BaseISLESAblationConfig):
        self.config = config
        self.device = self._setup_device()
        self.amp_enabled = bool(config.USE_AMP and self.device.type == "cuda")
        self.model = build_model(config).to(self.device)
        self.loss_fn = build_ablation_loss(config.LOSS_COMBO, config)
        print(f"  Loss function    : {self.loss_fn}")

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        self.scheduler = None
        self.es = (
            EarlyStopping(config.EARLY_STOPPING_PATIENCE, config.EARLY_STOPPING_MIN_DELTA)
            if config.EARLY_STOPPING else None
        )
        self.writer = None
        self.ema_val_score = None

    def _setup_device(self) -> torch.device:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            torch.backends.cudnn.benchmark = True
            props = torch.cuda.get_device_properties(0)
            print(f"\n  GPU : {props.name} ({props.total_memory / 1e9:.1f} GB)")
        else:
            device = torch.device("cpu")
            print("\n  No GPU available, running on CPU")
        return device

    def _train_epoch(self, large_loader, small_loader):
        self.model.train()
        losses, dice_vals = [], []
        active = self.loss_fn.active_keys
        comp_log = {k: [] for k in active}

        large_iter = iter(large_loader)
        small_iter = iter(small_loader) if small_loader else None
        small_prob = getattr(self.config, "MULTI_RES_SMALL_PROB", 0.0)

        pbar = tqdm(range(len(large_loader)), desc="  Train", leave=False, ncols=115)
        for _ in pbar:
            use_small = small_iter is not None and np.random.random() < small_prob
            try:
                batch = next(small_iter) if use_small else next(large_iter)
            except StopIteration:
                if use_small:
                    small_iter = iter(small_loader)
                    batch = next(large_iter)
                else:
                    break

            x = batch["image"].to(self.device)
            y = batch["label"].to(self.device)
            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                logits, pred = self.model(x)
                loss = self.loss_fn(logits, y)

            if not torch.isfinite(loss) or loss.item() > 1e4:
                print(f"\n  Skipping batch: non-finite/large loss={loss.item():.4f}")
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.GRADIENT_CLIP)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.scheduler and self.config.LR_SCHEDULER == "onecycle":
                self.scheduler.step()

            with torch.no_grad():
                d = dice_score(pred, y)
            losses.append(loss.item())
            dice_vals.append(d.item())
            for key in active:
                comp_log[key].append(self.loss_fn.last_components.get(key, 0.0))

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                dice=f"{d.item():.4f}",
                res="S" if use_small else "L",
            )

        comp_means = {k: float(np.mean(v)) if v else 0.0 for k, v in comp_log.items()}
        print("\n    Components (train) - " + "  ".join(
            f"{k}:{comp_means[k]:.4f}" for k in active
        ))
        return (
            float(np.mean(losses)) if losses else 0.0,
            float(np.mean(dice_vals)) if dice_vals else 0.0,
            comp_means,
        )

    @torch.no_grad()
    def _val_epoch(self, patch_loader, full_loader):
        self.model.eval()
        active = self.loss_fn.active_keys
        patch_losses = []
        comp_log = {k: [] for k in active}

        for batch in tqdm(patch_loader, desc="  Val-L", leave=False, ncols=115):
            x = batch["image"].to(self.device)
            y = batch["label"].to(self.device)
            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                logits, _ = self.model(x)
                loss = self.loss_fn(logits, y)
            patch_losses.append(loss.item())
            for key in active:
                comp_log[key].append(self.loss_fn.last_components.get(key, 0.0))

        val_loss = float(np.mean(patch_losses)) if patch_losses else 0.0
        comp_means = {k: float(np.mean(v)) if v else 0.0 for k, v in comp_log.items()}

        dice_scores = []
        missed_rates = []
        for batch in tqdm(full_loader, desc="  Val-D", leave=False, ncols=115):
            x = batch["image"].to(self.device)
            y = batch["label"]
            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                _, pred = self.model(x)

            pred_bin = (pred[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
            gt_bin = y[0, 0].numpy().astype(np.uint8)
            pred_bin = remove_small_components(pred_bin, min_size=self.config.MIN_CC_SIZE)

            inter = (pred_bin * gt_bin).sum()
            union = pred_bin.sum() + gt_bin.sum()
            dice_scores.append((2.0 * inter + 1e-5) / (union + 1e-5))

            mr, _, _ = compute_missed_lesion_rate(
                pred_bin,
                gt_bin,
                overlap_threshold=self.config.MISSED_OVERLAP_THRESHOLD,
                min_gt_cc_size=self.config.MIN_GT_CC_SIZE,
            )
            missed_rates.append(mr)

        return (
            val_loss,
            float(np.mean(dice_scores)) if dice_scores else 0.0,
            float(np.mean(missed_rates)) if missed_rates else 0.0,
            comp_means,
        )

    def train(self, train_adcs, train_dwis, train_masks, val_adcs, val_dwis, val_masks):
        out_dir = Path(self.config.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        log_dir = out_dir / "tensorboard"
        log_dir.mkdir(exist_ok=True)
        self.writer = SummaryWriter(str(log_dir))

        large_loader, small_loader = make_train_loaders(
            train_adcs, train_dwis, train_masks, self.config
        )
        val_patch_loader = make_val_patch_loader(val_adcs, val_dwis, val_masks, self.config)
        val_full_loader = make_eval_loader(val_adcs, val_dwis, val_masks, self.config)

        if self.config.LR_SCHEDULER == "onecycle":
            self.scheduler = optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.config.LEARNING_RATE,
                epochs=self.config.EPOCHS,
                steps_per_epoch=len(large_loader),
                pct_start=self.config.ONECYCLE_PCT_START,
                div_factor=self.config.ONECYCLE_DIV_FACTOR,
                final_div_factor=self.config.ONECYCLE_FINAL_DIV_FACTOR,
                anneal_strategy="cos",
            )

        active = self.loss_fn.active_keys
        history = {k: [] for k in [
            "train_loss", "train_dice", "val_loss", "val_dice",
            "val_missed_rate", "val_score", "ema_val_score", "lr",
        ] + [f"train_{k}_comp" for k in active] + [f"val_{k}_comp" for k in active]}

        best_score = -1.0
        start_time = time.time()
        header = (
            f"{'Ep':>5} | {'TrLoss':>8} | {'TrDice':>7} | {'VLoss':>8} | "
            f"{'VDice':>7} | {'VMiss':>6} | {'VScore':>7} | {'EMA':>7} | "
            f"{'LR':>10} | {'Time':>5}"
        )
        print(f"\n{header}\n{'-' * len(header)}")

        for epoch in range(1, self.config.EPOCHS + 1):
            t0 = time.time()
            train_loss, train_dice, train_comp = self._train_epoch(large_loader, small_loader)
            val_loss, val_dice, val_missed, val_comp = self._val_epoch(
                val_patch_loader, val_full_loader
            )
            lr = self.optimizer.param_groups[0]["lr"]
            val_score = val_dice - self.config.MISSED_PENALTY_WEIGHT * val_missed
            self.ema_val_score = (
                val_score if self.ema_val_score is None
                else self.config.EMA_DECAY * self.ema_val_score
                + (1.0 - self.config.EMA_DECAY) * val_score
            )

            history["train_loss"].append(train_loss)
            history["train_dice"].append(train_dice)
            history["val_loss"].append(val_loss)
            history["val_dice"].append(val_dice)
            history["val_missed_rate"].append(val_missed)
            history["val_score"].append(val_score)
            history["ema_val_score"].append(self.ema_val_score)
            history["lr"].append(lr)
            for key in active:
                history[f"train_{key}_comp"].append(train_comp.get(key, 0.0))
                history[f"val_{key}_comp"].append(val_comp.get(key, 0.0))

            self.writer.add_scalars("Loss/train_vs_val", {"train": train_loss, "val": val_loss}, epoch)
            self.writer.add_scalars("Dice/train_vs_val", {"train": train_dice, "val": val_dice}, epoch)
            self.writer.add_scalar("Val/missed_rate", val_missed, epoch)
            self.writer.add_scalar("Val/score", val_score, epoch)
            self.writer.add_scalar("Val/ema_score", self.ema_val_score, epoch)
            self.writer.add_scalar("LR", lr, epoch)
            for key in active:
                self.writer.add_scalar(f"TrainComponents/{key}", train_comp.get(key, 0.0), epoch)
                self.writer.add_scalar(f"ValComponents/{key}", val_comp.get(key, 0.0), epoch)

            is_best = self.ema_val_score > best_score
            if is_best:
                best_score = self.ema_val_score
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "val_dice": val_dice,
                    "val_score": val_score,
                    "ema_val_score": self.ema_val_score,
                    "val_missed_rate": val_missed,
                    "in_channels": self.config.IMAGE_CHANNEL,
                    "base_filters": self.config.BASE_FILTERS,
                    "dropout": self.config.DROPOUT,
                    "size_tau": self.config.SIZE_TAU,
                    "size_threshold": int(self.config.SIZE_TAU),
                    "model_id": self.config.MODEL_ID,
                    "loss_combo": self.config.LOSS_COMBO,
                    "target_shape_dhw": [
                        self.config.IMAGE_DEPTH,
                        self.config.IMAGE_HEIGHT,
                        self.config.IMAGE_WIDTH,
                    ],
                    "patch_size": list(self.config.PATCH_SIZE),
                }, str(out_dir / "best_model.pth"))

            if self.config.SAVE_CHECKPOINTS and epoch % self.config.SAVE_EVERY == 0:
                ckpt_dir = out_dir / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "val_dice": val_dice,
                    "ema_val_score": self.ema_val_score,
                }, str(ckpt_dir / f"ckpt_epoch_{epoch:04d}.pth"))

            note = " *" if is_best else ""
            if self.es and self.es.counter > 0:
                note += f" ES{self.es.counter}/{self.es.patience}"
            print(
                f"  {epoch:5d} | {train_loss:8.4f} | {train_dice:7.4f} | "
                f"{val_loss:8.4f} | {val_dice:7.4f} | {val_missed:6.3f} | "
                f"{val_score:7.4f} | {self.ema_val_score:7.4f} | "
                f"{lr:10.2e} | {time.time() - t0:4.1f}s |{note}"
            )

            if self.es and self.es(self.ema_val_score, epoch):
                print(
                    f"\n  Early stopping at epoch {epoch}; "
                    f"best EMA={self.es.best_score:.4f} @ epoch {self.es.best_epoch}"
                )
                break

        self.writer.close()
        np.save(str(out_dir / "history.npy"), history)
        pd.DataFrame({k: v for k, v in history.items() if v}).to_csv(
            str(out_dir / "history.csv"),
            index=False,
        )
        print(
            f"\n  Training complete | best EMA val score={best_score:.4f} | "
            f"elapsed={(time.time() - start_time) / 60.0:.1f} min"
        )
        return history, best_score


# =============================================================================
# Inference and summaries
# =============================================================================

def _pick_gpu(primary: str, fallback: str) -> str:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        available = [x.strip() for x in res.stdout.strip().split("\n") if x.strip()]
        if available and primary not in available:
            print(f"  GPU {primary} not found; using fallback {fallback}")
            return fallback
    except Exception:
        pass
    return primary


def spawn_infer_metrics(config: BaseISLESAblationConfig, split_csv: str) -> subprocess.Popen:
    script = str(Path(__file__).parent / "infer_stroke_cont_sizepen.py")
    gpu_id = _pick_gpu(config.INFER_GPU_ID, config.INFER_GPU_FB)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    cmd = [
        sys.executable,
        script,
        "--model_dir", config.OUTPUT_DIR,
        "--split_csv", split_csv,
        "--size_tau", str(config.SIZE_TAU),
        "--split", "test",
        "--gpu_id", gpu_id,
    ]
    out_dir = Path(config.OUTPUT_DIR)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=open(str(out_dir / "infer_metrics_stdout.log"), "w"),
        stderr=open(str(out_dir / "infer_metrics_stderr.log"), "w"),
    )
    print(f"  Metrics inference PID={proc.pid} GPU={gpu_id}")
    print(f"     {' '.join(cmd)}")
    return proc


def spawn_infer_visual(config: BaseISLESAblationConfig, split_csv: str) -> subprocess.Popen:
    script = str(Path(__file__).parent / "infer_stroke_sweep_visual.py")
    gpu_id = _pick_gpu(config.INFER_GPU_ID, config.INFER_GPU_FB)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    cmd = [
        sys.executable,
        script,
        "--model_dir", config.OUTPUT_DIR,
        "--split_csv", split_csv,
        "--model_id", str(config.MODEL_ID),
        "--size_threshold", str(int(config.SIZE_TAU)),
        "--split", "test",
        "--gpu_id", gpu_id,
    ]
    out_dir = Path(config.OUTPUT_DIR)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=open(str(out_dir / "infer_visual_stdout.log"), "w"),
        stderr=open(str(out_dir / "infer_visual_stderr.log"), "w"),
    )
    print(f"  Visual inference  PID={proc.pid} GPU={gpu_id}")
    print(f"     {' '.join(cmd)}")
    return proc


def _read_inference_json(model_dir: str) -> dict:
    path = Path(model_dir) / "inference" / "inference_summary.json"
    if not path.exists():
        return {}
    with open(str(path)) as f:
        return json.load(f)


def _compute_volume_error(model_dir: str) -> float:
    path = Path(model_dir) / "inference" / "results_test.csv"
    if not path.exists():
        return float("nan")
    try:
        df = pd.read_csv(str(path))
        if "threshold" in df.columns and "dice" in df.columns:
            df = df.loc[df.groupby("sample")["dice"].idxmax()]
        if "gt_vol_ml" not in df.columns or "pred_vol_ml" not in df.columns:
            return float("nan")
        err = np.abs(df["pred_vol_ml"].values - df["gt_vol_ml"].values) / (
            df["gt_vol_ml"].values + 1e-3
        )
        return float(np.nanmean(err))
    except Exception as exc:
        print(f"  Volume error computation failed: {exc}")
        return float("nan")


def write_final_summary(summary: dict, config: BaseISLESAblationConfig) -> None:
    infer_j = _read_inference_json(config.OUTPUT_DIR)
    summary["test_dice"] = infer_j.get("best_mean_dice", float("nan"))
    summary["best_threshold"] = infer_j.get("best_threshold", float("nan"))
    threshold_table = infer_j.get("threshold_table", [])
    if threshold_table:
        best_row = max(threshold_table, key=lambda r: r.get("mean_dice", 0))
        summary["test_detection_rate"] = best_row.get("mean_detection", float("nan"))
    else:
        summary["test_detection_rate"] = float("nan")
    summary["test_vol_err"] = _compute_volume_error(config.OUTPUT_DIR)

    out_dir = Path(config.OUTPUT_DIR)
    with open(str(out_dir / "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    root_csv = Path(config.OUTPUT_BASE) / "isles_ablation_summary.csv"
    root_csv.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([summary])
    if root_csv.exists():
        prev = pd.read_csv(str(root_csv))
        prev = prev[prev["loss_combo"] != config.LOSS_COMBO]
        row_df = pd.concat([prev, row_df], ignore_index=True)
    row_df.to_csv(str(root_csv), index=False)
    print(f"\n  Summary written: {out_dir / 'training_summary.json'}")
    print(f"  Aggregate CSV   : {root_csv}")


# =============================================================================
# Main
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="ISLES-2022 single-split loss ablation")
    parser.add_argument("--loss", required=True, help=f"One of: {VALID_COMBOS}")
    parser.add_argument("--train_gpu", default=None, help="Physical GPU ID for training")
    parser.add_argument("--infer_gpu", default=None, help="Physical GPU ID for inference")
    parser.add_argument("--infer_gpu_fb", default=None, help="Fallback inference GPU")
    parser.add_argument("--isles_root", default=None, help="Override ISLES-2022 root")
    parser.add_argument("--dataset_csv", default=None, help="Override manifest CSV path")
    parser.add_argument("--output_base", default=None, help="Override output root")
    parser.add_argument("--refresh_csv", action="store_true", help="Rebuild ISLES manifest CSV")
    parser.add_argument("--no_infer", action="store_true", help="Skip both inference scripts")
    parser.add_argument("--compile_only", action="store_true", help="Only refresh summary from existing inference")
    parser.add_argument("--sanity", action="store_true", help="2-epoch small-batch smoke test")
    parser.add_argument("--epochs", type=int, default=None, help="Override EPOCHS")
    parser.add_argument("--batch_size", type=int, default=None, help="Override BATCH_SIZE")
    parser.add_argument("--num_workers", type=int, default=None, help="Override NUM_WORKERS")
    return parser.parse_args()


def main():
    args = parse_args()
    combo = normalize_loss_combo(args.loss)

    config = get_base_config()
    if args.isles_root:
        config.ISLES_ROOT = args.isles_root
    if args.dataset_csv:
        config.DATASET_CSV = args.dataset_csv
    if args.output_base:
        config.OUTPUT_BASE = args.output_base
    set_loss_combo(config, combo)

    if args.infer_gpu is not None:
        config.INFER_GPU_ID = args.infer_gpu
    if args.infer_gpu_fb is not None:
        config.INFER_GPU_FB = args.infer_gpu_fb
    config.TRAIN_GPU_ID = os.environ.get("CUDA_VISIBLE_DEVICES", _REQUESTED_TRAIN_GPU)

    if args.epochs is not None:
        config.EPOCHS = args.epochs
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.num_workers is not None:
        config.NUM_WORKERS = args.num_workers
    if args.sanity:
        config.EPOCHS = 2
        config.SAVE_CHECKPOINTS = False
        config.EARLY_STOPPING = False
        config.N_PATCHES = 2
        config.VAL_N_PATCHES = 2
        config.BATCH_SIZE = 4
        config.NUM_WORKERS = min(config.NUM_WORKERS, 4)
        print("\n  SANITY MODE - 2 epochs, small batches\n")

    df = build_isles_manifest(config, refresh=args.refresh_csv)
    train_df, val_df, test_df, split_csv = make_standard_split(df, config, config.OUTPUT_DIR)
    train_adcs, train_dwis, train_masks = paths_from_df(train_df)
    val_adcs, val_dwis, val_masks = paths_from_df(val_df)

    print("\n" + "=" * 78)
    print("  ISLES-2022 LOSS ABLATION - SINGLE 80/10/10 SPLIT")
    print(f"  Loss combo   : {config.LOSS_COMBO}")
    print(f"  Allowed      : {VALID_COMBOS}")
    print(f"  Split CSV    : {split_csv}")
    print(f"  Output dir   : {config.OUTPUT_DIR}")
    print(f"  Train GPU    : {os.environ.get('CUDA_VISIBLE_DEVICES', '?')}")
    print(f"  Infer GPU    : {config.INFER_GPU_ID} (fb={config.INFER_GPU_FB})")
    print("=" * 78)
    print_isles_config(config, len(train_df), len(val_df), len(test_df))

    if args.compile_only:
        summary_path = Path(config.OUTPUT_DIR) / "training_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"No training_summary.json found at {summary_path}")
        with open(str(summary_path)) as f:
            summary = json.load(f)
        write_final_summary(summary, config)
        return

    wall_start = time.time()
    try:
        trainer = ISLESAblationTrainer(config)
        history, best_score = trainer.train(
            train_adcs,
            train_dwis,
            train_masks,
            val_adcs,
            val_dwis,
            val_masks,
        )
    except Exception:
        print(f"\n  Training failed for loss={config.LOSS_COMBO}")
        traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
        raise

    summary = {
        "loss_combo": config.LOSS_COMBO,
        "model_id": config.MODEL_ID,
        "best_ema_val_score": float(best_score),
        "final_val_dice": float(history["val_dice"][-1]) if history["val_dice"] else 0.0,
        "final_val_missed": float(history["val_missed_rate"][-1]) if history["val_missed_rate"] else 0.0,
        "best_val_dice": float(max(history["val_dice"])) if history["val_dice"] else 0.0,
        "total_epochs": len(history["train_loss"]),
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "split_csv": split_csv,
        "test_dice": float("nan"),
        "test_detection_rate": float("nan"),
        "test_vol_err": float("nan"),
        "best_threshold": float("nan"),
    }
    summary_path = Path(config.OUTPUT_DIR) / "training_summary.json"
    with open(str(summary_path), "w") as f:
        json.dump(summary, f, indent=2)

    del trainer
    torch.cuda.empty_cache()
    gc.collect()

    if not args.sanity and not args.no_infer:
        infer_jobs = [
            ("metrics", spawn_infer_metrics),
            ("visual", spawn_infer_visual),
        ]
        print(f"\n  Running {len(infer_jobs)} inference step(s) sequentially")
        for kind, spawn_fn in infer_jobs:
            proc = spawn_fn(config, split_csv)
            proc.wait()
            status = "ok" if proc.returncode == 0 else "failed"
            print(f"     {kind:<8} PID={proc.pid} exit={proc.returncode} ({status})")

    write_final_summary(summary, config)
    print(
        f"\n  COMPLETE loss={config.LOSS_COMBO} "
        f"wall_time={(time.time() - wall_start) / 60.0:.1f} min"
    )


if __name__ == "__main__":
    main()

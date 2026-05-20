"""
train_ablation_kfold.py
=======================
10-fold cross-validation training for the loss-function ablation study.

Pass  --loss <COMBO>  to choose which combination to train.
All other hyperparameters (architecture, data, augmentation, optimiser)
are IDENTICAL across every run — the only variable is the loss function.

14 available combinations (specify EXACTLY as shown):
  Single  :  D   T   F   S
  Pairs   :  D+T   T+F   F+S   S+D   F+D   S+T
  Triples :  D+T+F   T+F+S   F+S+D   D+T+S

  D = Dice   T = Tversky   F = Focal   S = ContSizePenalty(τ=600)

═══════════════════════════════════════════════════════════════════════
OUTPUT STRUCTURE
═══════════════════════════════════════════════════════════════════════

  log_ablation/
    D/
      fold00/
        best_model.pth          ← model with best EMA val score
        history.csv             ← per-epoch metrics
        training_summary.json   ← fold-level summary
        split_ablation_fold00.csv
        tensorboard/
        inference/              ← infer_stroke_cont_sizepen.py output
          inference_summary.json
          threshold_summary.csv
          results_test.csv
          slice_vis/
    T/ … D+T+S/
    ablation_kfold_summary.csv  ← per-fold × per-combo (written at end)
    ablation_kfold_final.csv    ← aggregated mean ± std per combo

═══════════════════════════════════════════════════════════════════════
USAGE
═══════════════════════════════════════════════════════════════════════

  # All 10 folds for loss D+T on GPU 1, inference on GPU 2
  python train_ablation_kfold.py --loss D+T --train_gpu 1 --infer_gpu 2

  # Single fold 3
  python train_ablation_kfold.py --loss F+S --fold 3 --train_gpu 1 --infer_gpu 2

  # Sanity check (2 epochs, tiny batches)
  python train_ablation_kfold.py --loss D --sanity

  # After training: compile summary from already-written JSON files
  python train_ablation_kfold.py --loss D+T --compile_only

  # After ALL combos have been trained: global ablation comparison
  python train_ablation_kfold.py --global_summary

IMPORTANT — inference script compatibility shims:
  infer_stroke_cont_sizepen.py does: from train_stroke_cont_sizepen import AttentionUNet3D
  infer_stroke_sweep_visual.py  does: from train_stroke_sweep         import AttentionUNet3D
  This script auto-writes thin shims on startup so both inference scripts
  can locate the model class without modification.
"""

# ── GPU MUST be set before any CUDA call or torch import ────────────────────
import argparse
import os
import sys

# Parse --train_gpu early (before torch import) so CUDA_VISIBLE_DEVICES is
# set before any CUDA initialisation.
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--train_gpu", default=None)
_pre_args, _ = _pre_parser.parse_known_args()
if _pre_args.train_gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _pre_args.train_gpu
elif "CUDA_VISIBLE_DEVICES" not in os.environ:
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"   # sensible default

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
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# ── Import training utilities from the existing sweep script ────────────────
from train_stroke_sweep_copy import (
    TriModalDataset,
    AttentionUNet3D,
    build_model,
    build_size_stratified_sampler,
    dice_score,
    compute_missed_lesion_rate,
    EarlyStopping,
    sliding_window_tta,
    sliding_window_inference,
    remove_small_components,
    make_train_loaders,
    make_val_patch_loader,
    make_eval_loader,
)

# ── Import ablation config ───────────────────────────────────────────────────
from config_loss_fxn_ablation import (
    N_FOLDS,
    VALID_COMBOS,
    COMBO_TO_ID,
    LOSS_COMBINATIONS,
    BaseAblationConfig,
    get_base_config,
    build_ablation_loss,
    set_loss_combo,
    set_fold_output_dir,
    print_ablation_config,
)

# ── Auto-write inference-script compatibility shims ─────────────────────────
# infer_stroke_cont_sizepen.py and infer_stroke_sweep_visual.py look for
# specific module names to import AttentionUNet3D from.  These one-line
# shims redirect to train_stroke_sweep_copy without modifying inference code.
def _ensure_inference_shims():
    script_dir = Path(__file__).parent
    shims = {
        "train_stroke_cont_sizepen.py": (
            "# Auto-generated shim — enables infer_stroke_cont_sizepen.py\n"
            "from train_stroke_sweep_copy import AttentionUNet3D  # noqa: F401\n"
        ),
        "train_stroke_sweep.py": (
            "# Auto-generated shim — enables infer_stroke_sweep_visual.py\n"
            "from train_stroke_sweep_copy import AttentionUNet3D  # noqa: F401\n"
        ),
    }
    for fname, content in shims.items():
        p = script_dir / fname
        if not p.exists():
            p.write_text(content)
            print(f"  ✍  Shim written → {p.name}")

_ensure_inference_shims()


# ══════════════════════════════════════════════════════════════════════
# SECTION 1: FOLD DATA SPLITTING
# ══════════════════════════════════════════════════════════════════════

def make_sequential_chunks(csv_path: str, n_folds: int = N_FOLDS):
    """
    Read dataset CSV and split into n_folds sequential (non-shuffled) chunks.
    Returns (chunks, total_n) where chunks is a list of DataFrames.
    """
    df = pd.read_csv(csv_path)
    n  = len(df)
    chunk_indices = np.array_split(np.arange(n), n_folds)
    chunks = [df.iloc[idx].reset_index(drop=True) for idx in chunk_indices]
    sizes  = [len(c) for c in chunks]
    print(f"\n  Dataset: {n} samples → {n_folds} sequential chunks")
    print(f"  Chunk sizes: {sizes}")
    return chunks, n


def get_fold_dataframes(chunks, fold_k: int, n_folds: int = N_FOLDS):
    """
    Return (train_df, val_df, test_df, test_idx, val_idx, train_idxs)
    using the formula:
        test  = chunk[(k−1) % n_folds]
        val   = chunk[(k−2) % n_folds]   ← left-adjacent to test
        train = remaining 8 chunks
    """
    test_idx   = (fold_k - 1) % n_folds
    val_idx    = (fold_k - 2) % n_folds
    train_idxs = [i for i in range(n_folds) if i != test_idx and i != val_idx]

    test_df  = chunks[test_idx]
    val_df   = chunks[val_idx]
    train_df = pd.concat([chunks[i] for i in train_idxs], ignore_index=True)
    return train_df, val_df, test_df, test_idx, val_idx, train_idxs


def paths_from_df(df: pd.DataFrame):
    return df["adc"].tolist(), df["dwi"].tolist(), df["mask"].tolist()


# ══════════════════════════════════════════════════════════════════════
# SECTION 2: SPLIT CSV WRITER
# ══════════════════════════════════════════════════════════════════════

def save_split_csv(train_df, val_df, test_df,
                   fold_k: int, output_dir: str) -> str:
    """
    Write split_ablation_fold{k:02d}.csv  (adc, dwi, mask, split columns).
    Compatible with both inference scripts' --split_csv argument.
    """
    td = train_df.copy(); td["split"] = "train"
    vd = val_df.copy();   vd["split"] = "val"
    xd = test_df.copy();  xd["split"] = "test"

    full = pd.concat([td, vd, xd], ignore_index=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(output_dir) / f"split_ablation_fold{fold_k:02d}.csv"
    full.to_csv(str(out_path), index=False)
    return str(out_path)


# ══════════════════════════════════════════════════════════════════════
# SECTION 3: ABLATION TRAINER
# ══════════════════════════════════════════════════════════════════════

class AblationTrainer:
    """
    Self-contained trainer for one loss combination, one fold.

    Differences vs Trainer in train_stroke_sweep_copy.py:
      • Loss function is AblationLoss (any combo of D / T / F / S)
      • Component names in history are dynamic ("train_D_comp" etc.)
      • richer per-epoch console output including component breakdown
      • Checkpoint stores loss_combo + size_tau for inference compatibility
    """

    def __init__(self, config: BaseAblationConfig):
        self.config = config
        self.device = self._setup_device()
        self.model  = build_model(config).to(self.device)
        self.loss_fn= build_ablation_loss(config.LOSS_COMBO, config)
        print(f"  Loss function    : {self.loss_fn}")

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )
        self.scaler    = torch.amp.GradScaler("cuda", enabled=config.USE_AMP)
        self.scheduler = None
        self.es        = (EarlyStopping(config.EARLY_STOPPING_PATIENCE,
                                        config.EARLY_STOPPING_MIN_DELTA)
                          if config.EARLY_STOPPING else None)
        self.writer         = None
        self.ema_val_score  = None

    # ─────────────────────────────────────────────────────────────────
    def _setup_device(self) -> torch.device:
        if torch.cuda.is_available():
            device = torch.device("cuda")
            torch.backends.cudnn.benchmark = True
            props  = torch.cuda.get_device_properties(0)
            print(f"\n  GPU : {props.name}  ({props.total_memory/1e9:.1f} GB)")
        else:
            device = torch.device("cpu")
            print("\n  ⚠  No GPU available — running on CPU")
        return device

    # ─────────────────────────────────────────────────────────────────
    def _train_epoch(self, large_loader, small_loader):
        self.model.train()
        total_losses, dice_m = [], []
        active = self.loss_fn.active_keys
        comp_log = {k: [] for k in active}

        small_prob = getattr(self.config, "MULTI_RES_SMALL_PROB", 0.0)
        large_iter = iter(large_loader)
        small_iter = iter(small_loader) if small_loader else None
        n_steps    = len(large_loader)

        pbar = tqdm(range(n_steps), desc="  Train", leave=False, ncols=115)
        for _ in pbar:
            use_small = (small_iter is not None
                         and np.random.random() < small_prob)
            try:
                batch = next(small_iter) if use_small else next(large_iter)
            except StopIteration:
                if use_small:
                    small_iter = iter(small_loader)
                    batch      = next(large_iter)
                else:
                    break

            x = batch["image"].to(self.device)
            y = batch["label"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.config.USE_AMP):
                logits, pred = self.model(x)
                loss         = self.loss_fn(logits, y)

            if not torch.isfinite(loss) or loss.item() > 1e4:
                print(f"\n  ⚠  Skipping batch — loss={loss.item():.4f} "
                      f"res={'S' if use_small else 'L'}")
                self.optimizer.zero_grad(set_to_none=True)
                continue

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.GRADIENT_CLIP)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.scheduler and self.config.LR_SCHEDULER == "onecycle":
                self.scheduler.step()

            with torch.no_grad():
                d = dice_score(pred, y)

            total_losses.append(loss.item())
            dice_m.append(d.item())
            for k in active:
                comp_log[k].append(
                    self.loss_fn.last_components.get(k, 0.0))

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                dice=f"{d.item():.4f}",
                res="S" if use_small else "L",
            )

        comp_means = {
            k: float(np.mean(v)) if v else 0.0
            for k, v in comp_log.items()
        }
        # Console component summary
        comp_str = "  ".join(
            f"{k}:{comp_means[k]:.4f}" for k in active)
        print(f"\n    Components (train) — {comp_str}")

        return (
            float(np.mean(total_losses)) if total_losses else 0.0,
            float(np.mean(dice_m))       if dice_m       else 0.0,
            comp_means,
        )

    # ─────────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _val_epoch(self, patch_loader, full_loader):
        """
        Two-stage validation:
          Stage 1 — patched loss (pos_ratio=0.0 for fair comparison)
          Stage 2 — full-volume sliding window for Dice + missed rate
        """
        self.model.eval()
        active = self.loss_fn.active_keys

        # ── Stage 1: patched loss ──────────────────────────────────────
        patch_losses = []
        comp_log     = {k: [] for k in active}

        for batch in tqdm(patch_loader, desc="  Val-L", leave=False, ncols=115):
            x = batch["image"].to(self.device)
            y = batch["label"].to(self.device)

            with torch.amp.autocast("cuda", enabled=self.config.USE_AMP):
                logits, _ = self.model(x)
                loss       = self.loss_fn(logits, y)

            patch_losses.append(loss.item())
            for k in active:
                comp_log[k].append(
                    self.loss_fn.last_components.get(k, 0.0))

        val_loss   = float(np.mean(patch_losses)) if patch_losses else 0.0
        comp_means = {
            k: float(np.mean(v)) if v else 0.0
            for k, v in comp_log.items()
        }

        # ── Stage 2: full-volume Dice + missed lesion rate ─────────────
        dice_scores  = []
        missed_rates = []

        for batch in tqdm(full_loader, desc="  Val-D", leave=False, ncols=115):
            x = batch["image"].to(self.device)
            y = batch["label"]               # keep on CPU for numpy ops

            with torch.amp.autocast("cuda", enabled=self.config.USE_AMP):
                _, pred = self.model(x)

            pred_bin = (pred[0, 0].cpu().numpy() > 0.5).astype(np.uint8)
            gt_bin   = y[0, 0].numpy().astype(np.uint8)

            pred_bin = remove_small_components(
                pred_bin, min_size=self.config.MIN_CC_SIZE)

            # Dice
            sm    = 1e-5
            inter = (pred_bin * gt_bin).sum()
            union = pred_bin.sum() + gt_bin.sum()
            dice_scores.append((2.0 * inter + sm) / (union + sm))

            # Missed lesion rate
            mr, _, _ = compute_missed_lesion_rate(
                pred_bin, gt_bin,
                overlap_threshold=self.config.MISSED_OVERLAP_THRESHOLD,
                min_gt_cc_size=self.config.MIN_GT_CC_SIZE,
            )
            missed_rates.append(mr)

        val_dice   = float(np.mean(dice_scores))  if dice_scores  else 0.0
        val_missed = float(np.mean(missed_rates)) if missed_rates else 0.0

        return val_loss, val_dice, val_missed, comp_means

    # ─────────────────────────────────────────────────────────────────
    def train(self, train_adcs, train_dwis, train_masks,
              val_adcs,   val_dwis,   val_masks):
        """
        Full training run for one fold.  Returns (history, best_ema_score).
        """
        out_dir = Path(self.config.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)

        log_dir = out_dir / "tensorboard"
        log_dir.mkdir(exist_ok=True)
        self.writer = SummaryWriter(str(log_dir))

        large_loader, small_loader = make_train_loaders(
            train_adcs, train_dwis, train_masks, self.config)
        val_patch_loader = make_val_patch_loader(
            val_adcs, val_dwis, val_masks, self.config)
        val_full_loader  = make_eval_loader(
            val_adcs, val_dwis, val_masks, self.config)

        # OneCycleLR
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

        # ── History dict — standard + dynamic component keys ───────────
        active    = self.loss_fn.active_keys
        hist_keys = [
            "train_loss", "train_dice",
            "val_loss",   "val_dice",
            "val_missed_rate", "val_score", "ema_val_score", "lr",
        ] + [f"train_{k}_comp" for k in active] \
          + [f"val_{k}_comp"   for k in active]
        history   = {k: [] for k in hist_keys}

        best_score = -1.0
        ema_decay  = self.config.EMA_DECAY
        miss_pen   = self.config.MISSED_PENALTY_WEIGHT

        # Header
        combo     = self.config.LOSS_COMBO
        fold_str  = f"Fold {self.config.FOLD:02d}  |  Loss: {combo}"
        header = (
            f"{'Ep':>5} │ {'TrLoss':>8} │ {'TrDice':>7} │ "
            f"{'VLoss':>8} │ {'VDice':>7} │ {'VMiss':>6} │ "
            f"{'VScore':>7} │ {'EMA':>7} │ {'LR':>10} │ {'Time':>5}"
        )
        sep = "─" * len(header)
        print(f"\n  {fold_str}")
        print(f"\n{header}\n{sep}")

        start_time = time.time()

        for epoch in range(1, self.config.EPOCHS + 1):
            t0            = time.time()
            tl, td, tc    = self._train_epoch(large_loader, small_loader)
            vl, vd, vm, vc = self._val_epoch(val_patch_loader, val_full_loader)
            lr            = self.optimizer.param_groups[0]["lr"]
            et            = time.time() - t0

            # Composite val score
            val_score = vd - miss_pen * vm

            # EMA smoothing
            if self.ema_val_score is None:
                self.ema_val_score = val_score
            else:
                self.ema_val_score = (ema_decay * self.ema_val_score
                                      + (1.0 - ema_decay) * val_score)

            # ── History ───────────────────────────────────────────────
            history["train_loss"].append(tl)
            history["train_dice"].append(td)
            history["val_loss"].append(vl)
            history["val_dice"].append(vd)
            history["val_missed_rate"].append(vm)
            history["val_score"].append(val_score)
            history["ema_val_score"].append(self.ema_val_score)
            history["lr"].append(lr)
            for k in active:
                history[f"train_{k}_comp"].append(tc.get(k, 0.0))
                history[f"val_{k}_comp"].append(vc.get(k, 0.0))

            # ── TensorBoard ───────────────────────────────────────────
            self.writer.add_scalars(
                "Loss/train_vs_val", {"train": tl, "val": vl}, epoch)
            self.writer.add_scalars(
                "Dice/train_vs_val", {"train": td, "val": vd}, epoch)
            self.writer.add_scalar("Val/missed_rate",   vm,                epoch)
            self.writer.add_scalar("Val/score",         val_score,         epoch)
            self.writer.add_scalar("Val/ema_score",     self.ema_val_score, epoch)
            self.writer.add_scalar("LR",                lr,                epoch)
            for k in active:
                self.writer.add_scalar(
                    f"TrainComponents/{k}", tc.get(k, 0.0), epoch)
                self.writer.add_scalar(
                    f"ValComponents/{k}",  vc.get(k, 0.0), epoch)

            # ── Best checkpoint ───────────────────────────────────────
            is_best = self.ema_val_score > best_score
            if is_best:
                best_score = self.ema_val_score
                torch.save({
                    "epoch":            epoch,
                    "model_state_dict": self.model.state_dict(),
                    "val_dice":         vd,
                    "val_score":        val_score,
                    "ema_val_score":    self.ema_val_score,
                    "val_missed_rate":  vm,
                    # ── architecture keys (needed by inference scripts) ─
                    "in_channels":      self.config.IMAGE_CHANNEL,
                    "base_filters":     self.config.BASE_FILTERS,
                    "dropout":          self.config.DROPOUT,
                    # ── v5 inference key ──────────────────────────────
                    "size_tau":         self.config.SIZE_TAU,
                    # ── sweep inference key ────────────────────────────
                    "size_threshold":   int(self.config.SIZE_TAU),
                    "model_id":         self.config.MODEL_ID,
                    # ── ablation metadata ─────────────────────────────
                    "loss_combo":       self.config.LOSS_COMBO,
                    "fold":             self.config.FOLD,
                }, str(out_dir / "best_model.pth"))

            # ── Periodic checkpoint ───────────────────────────────────
            if (self.config.SAVE_CHECKPOINTS
                    and epoch % self.config.SAVE_EVERY == 0):
                ckpt_dir = out_dir / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)
                torch.save({
                    "epoch":         epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state": self.optimizer.state_dict(),
                    "val_dice":      vd,
                    "ema_val_score": self.ema_val_score,
                }, str(ckpt_dir / f"ckpt_epoch_{epoch:04d}.pth"))

            # ── Console row ───────────────────────────────────────────
            note = " ⭐" if is_best else ""
            if self.es and self.es.counter > 0:
                note += f" ⏳{self.es.counter}/{self.es.patience}"
            print(
                f"  {epoch:5d} │ {tl:8.4f} │ {td:7.4f} │ "
                f"{vl:8.4f} │ {vd:7.4f} │ {vm:6.3f} │ "
                f"{val_score:7.4f} │ {self.ema_val_score:7.4f} │ "
                f"{lr:10.2e} │ {et:4.1f}s │{note}"
            )

            # ── Early stopping ────────────────────────────────────────
            if self.es and self.es(self.ema_val_score, epoch):
                print(
                    f"\n  ⚠  Early stopping at epoch {epoch}  "
                    f"best EMA={self.es.best_score:.4f} "
                    f"@ ep {self.es.best_epoch}"
                )
                break

        # ── Final bookkeeping ──────────────────────────────────────────
        self.writer.close()
        np.save(str(out_dir / "history.npy"), history)
        hist_df = pd.DataFrame({k: v for k, v in history.items() if v})
        hist_df.to_csv(str(out_dir / "history.csv"), index=False)

        elapsed = (time.time() - start_time) / 60.0
        print(
            f"\n  ✅ Fold {self.config.FOLD:02d} done  |  "
            f"best EMA val score = {best_score:.4f}  |  "
            f"elapsed = {elapsed:.1f} min"
        )
        return history, best_score


# ══════════════════════════════════════════════════════════════════════
# SECTION 4: INFERENCE SPAWNERS
# ══════════════════════════════════════════════════════════════════════

def _pick_gpu(primary: str, fallback: str) -> str:
    """Return primary GPU ID if available, else fallback."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        available = [x.strip() for x in res.stdout.strip().split("\n")]
        if primary not in available:
            print(f"  ⚠  GPU {primary} not found — using fallback {fallback}")
            return fallback
    except Exception:
        pass
    return primary


def spawn_infer_metrics(config: BaseAblationConfig,
                         split_csv: str) -> subprocess.Popen:
    """
    Launch infer_stroke_cont_sizepen.py (comprehensive metrics + causal analysis).
    This is the primary inference — produces inference_summary.json and
    results_test.csv that are used in the ablation summary.
    """
    script  = str(Path(__file__).parent / "infer_stroke_cont_sizepen.py")
    gpu_id  = _pick_gpu(config.INFER_GPU_ID, config.INFER_GPU_FB)
    env     = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id

    cmd = [
        sys.executable, script,
        "--model_dir",  config.OUTPUT_DIR,
        "--split_csv",  split_csv,
        "--size_tau",   str(config.SIZE_TAU),
        "--split",      "test",
        "--gpu_id",     gpu_id,
    ]
    log_dir = Path(config.OUTPUT_DIR)
    proc = subprocess.Popen(
        cmd, env=env,
        stdout=open(str(log_dir / "infer_metrics_stdout.log"), "w"),
        stderr=open(str(log_dir / "infer_metrics_stderr.log"), "w"),
    )
    print(f"  🚀 Metrics inference   PID={proc.pid}  GPU={gpu_id}")
    print(f"     {' '.join(cmd)}")
    return proc


def spawn_infer_visual(config: BaseAblationConfig,
                        split_csv: str) -> subprocess.Popen:
    """
    Launch infer_stroke_sweep_visual.py (slice-level visual inspection).
    Runs CONCURRENTLY with the metrics inference on the same GPU.
    """
    script  = str(Path(__file__).parent / "infer_stroke_sweep_visual.py")
    gpu_id  = _pick_gpu(config.INFER_GPU_ID, config.INFER_GPU_FB)
    env     = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id

    cmd = [
        sys.executable, script,
        "--model_dir",      config.OUTPUT_DIR,
        "--split_csv",      split_csv,
        "--model_id",       str(config.MODEL_ID),
        "--size_threshold", str(int(config.SIZE_TAU)),
        "--split",          "test",
        "--gpu_id",         gpu_id,
    ]
    # write visual inference logs to a separate sub-dir to avoid collision
    log_dir = Path(config.OUTPUT_DIR)
    proc = subprocess.Popen(
        cmd, env=env,
        stdout=open(str(log_dir / "infer_visual_stdout.log"), "w"),
        stderr=open(str(log_dir / "infer_visual_stderr.log"), "w"),
    )
    print(f"  🖼  Visual inference    PID={proc.pid}  GPU={gpu_id}")
    print(f"     {' '.join(cmd)}")
    return proc


# ══════════════════════════════════════════════════════════════════════
# SECTION 5: FOLD-LEVEL SUMMARY WRITER
# ══════════════════════════════════════════════════════════════════════

def _read_inference_json(model_dir: str) -> dict:
    """
    Attempt to read inference/inference_summary.json.
    Returns dict with defaults if not yet written.
    """
    p = Path(model_dir) / "inference" / "inference_summary.json"
    if p.exists():
        with open(str(p)) as f:
            return json.load(f)
    return {}


def _compute_volume_error(model_dir: str) -> tuple[float, float]:
    """
    Read inference/results_test.csv and compute mean absolute relative
    volume error:  |pred_vol_ml − gt_vol_ml| / (gt_vol_ml + 1e-3).
    Returns (mean_vol_err, std_vol_err).
    """
    p = Path(model_dir) / "inference" / "results_test.csv"
    if not p.exists():
        return float("nan"), float("nan")
    try:
        df = pd.read_csv(str(p))
        # Use best threshold per sample (highest dice)
        if "threshold" in df.columns:
            best_rows = df.loc[df.groupby("sample")["dice"].idxmax()]
        else:
            best_rows = df
        if "gt_vol_ml" not in best_rows.columns:
            return float("nan"), float("nan")
        gt  = best_rows["gt_vol_ml"].values
        pr  = best_rows["pred_vol_ml"].values
        err = np.abs(pr - gt) / (gt + 1e-3)
        return float(np.nanmean(err)), float(np.nanstd(err))
    except Exception as e:
        print(f"  ⚠  Volume error computation failed: {e}")
        return float("nan"), float("nan")


def _write_combo_summary(summaries: list[dict],
                          config: BaseAblationConfig) -> None:
    """
    Write ablation_kfold_summary.csv (one row per fold) and
    ablation_kfold_final.csv (aggregated mean±std per combo) to OUTPUT_BASE.
    Called once after all folds complete for this combo.
    """
    cv_dir = Path(config.OUTPUT_BASE)
    cv_dir.mkdir(parents=True, exist_ok=True)

    combo = config.LOSS_COMBO

    # ── Per-fold detail ────────────────────────────────────────────────
    # Read existing summary CSV if other combos have already been written
    summary_csv = cv_dir / "ablation_kfold_summary.csv"
    if summary_csv.exists():
        existing = pd.read_csv(str(summary_csv))
        # Drop any rows that belong to the current combo (re-run safety)
        existing = existing[existing["loss_combo"] != combo]
        new_df   = pd.DataFrame(summaries)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = pd.DataFrame(summaries)

    combined.to_csv(str(summary_csv), index=False)
    print(f"\n  💾 Per-fold summary    → {summary_csv}")

    # ── Aggregated final (recomputed from full summary CSV) ─────────
    _write_final_aggregate(combined, cv_dir)


def _write_final_aggregate(df: pd.DataFrame, cv_dir: Path) -> None:
    """Recompute and overwrite ablation_kfold_final.csv from full detail df."""
    if df.empty:
        return

    agg_rows = []
    metric_cols = [
        "best_ema_val_score", "final_val_dice",
        "test_dice",          "test_detection_rate",
        "test_vol_err",
    ]

    for combo, grp in df.groupby("loss_combo"):
        n    = len(grp)
        row  = {"loss_combo": combo, "n_folds": n,
                "combo_id": COMBO_TO_ID.get(str(combo), -1)}
        for col in metric_cols:
            if col in grp.columns:
                vals = grp[col].dropna()
                row[f"{col}_mean"] = round(float(vals.mean()), 4) if len(vals) else float("nan")
                row[f"{col}_std"]  = round(float(vals.std()),  4) if len(vals) else float("nan")
                row[f"best_fold_{col}"] = int(
                    grp.loc[grp[col].idxmax(), "fold"]
                ) if col != "test_vol_err" and not grp[col].isna().all() else -1
        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows)
    final_csv = cv_dir / "ablation_kfold_final.csv"
    agg_df.to_csv(str(final_csv), index=False)
    print(f"  💾 Aggregate summary   → {final_csv}")

    # ── Pretty-print aggregate table ──────────────────────────────────
    w = 112
    print(f"\n{'='*w}")
    print("  ABLATION K-FOLD — AGGREGATE RESULTS")
    print(f"{'='*w}")
    print(
        f"  {'Combo':<10} │ {'Folds':>5} │"
        f" {'ValDice':>14} │ {'TestDice':>14} │"
        f" {'DetRate':>14} │ {'VolErr':>14} │ {'BestFold(TestDice)':>18}"
    )
    print(f"  {'─'*108}")
    for _, r in agg_df.iterrows():
        vd_s  = f"{r.get('final_val_dice_mean', float('nan')):.4f}"      \
                f" ± {r.get('final_val_dice_std', float('nan')):.4f}"
        td_s  = f"{r.get('test_dice_mean', float('nan')):.4f}"           \
                f" ± {r.get('test_dice_std', float('nan')):.4f}"
        dr_s  = f"{r.get('test_detection_rate_mean', float('nan')):.4f}" \
                f" ± {r.get('test_detection_rate_std', float('nan')):.4f}"
        ve_s  = f"{r.get('test_vol_err_mean', float('nan')):.4f}"        \
                f" ± {r.get('test_vol_err_std', float('nan')):.4f}"
        bf    = int(r.get('best_fold_test_dice', -1))
        print(
            f"  {str(r['loss_combo']):<10} │ {int(r['n_folds']):>5} │"
            f" {vd_s:>14} │ {td_s:>14} │"
            f" {dr_s:>14} │ {ve_s:>14} │ {bf:>18d}"
        )
    print(f"{'='*w}\n")


# ══════════════════════════════════════════════════════════════════════
# SECTION 6: MAIN
# ══════════════════════════════════════════════════════════════════════

def print_fold_banner(fold_k: int, combo: str,
                       test_idx: int, val_idx: int,
                       train_idxs: list, n_train: int,
                       n_val: int, n_test: int) -> None:
    w = 76
    print(f"\n╔{'═'*w}╗")
    print(f"║  ABLATION FOLD  {fold_k:02d} / {N_FOLDS-1}"
          f"   |   Loss combo: {combo}"
          f"{' '*(w - 35 - len(combo))}║")
    print(f"║  Split: train={n_train} ({len(train_idxs)} chunks)"
          f"  val={n_val} (chunk {val_idx:02d})"
          f"  test={n_test} (chunk {test_idx:02d})"
          f"{' '*max(0, w - 50)}║")
    print(f"╚{'═'*w}╝")


def main():
    parser = argparse.ArgumentParser(
        description="Ablation 10-fold CV — loss function comparison"
    )
    parser.add_argument(
        "--loss", type=str, required=True,
        help=f"Loss combination. One of: {VALID_COMBOS}"
    )
    parser.add_argument(
        "--fold", type=int, default=-1,
        help="Which fold to run.  -1 = all 10 folds (default)."
    )
    parser.add_argument(
        "--train_gpu", type=str, default=None,
        help="Physical GPU ID for training (overrides CUDA_VISIBLE_DEVICES)."
    )
    parser.add_argument(
        "--infer_gpu", type=str, default=None,
        help="Physical GPU ID for inference subprocesses."
    )
    parser.add_argument(
        "--infer_gpu_fb", type=str, default=None,
        help="Fallback inference GPU if --infer_gpu is unavailable."
    )
    parser.add_argument(
        "--sanity", action="store_true",
        help="2-epoch sanity check: tiny batches, no checkpoints."
    )
    parser.add_argument(
        "--no_infer", action="store_true",
        help="Skip inference subprocesses after training."
    )
    parser.add_argument(
        "--compile_only", action="store_true",
        help="Skip training; compile summary from existing JSON files."
    )
    parser.add_argument(
        "--global_summary", action="store_true",
        help="Recompute ablation_kfold_final.csv from existing summary CSV."
    )
    args = parser.parse_args()

    # ── Global summary mode ──────────────────────────────────────────
    if args.global_summary:
        cfg_tmp = get_base_config()
        csv_p   = Path(cfg_tmp.OUTPUT_BASE) / "ablation_kfold_summary.csv"
        if csv_p.exists():
            _write_final_aggregate(pd.read_csv(str(csv_p)),
                                   Path(cfg_tmp.OUTPUT_BASE))
        else:
            print(f"  ❌ ablation_kfold_summary.csv not found at {csv_p}")
        return

    # ── Validate --loss ───────────────────────────────────────────────
    combo = args.loss.strip()
    if combo not in VALID_COMBOS:
        print(f"\n  ❌ Unknown --loss '{combo}'.")
        print(f"  Valid options: {VALID_COMBOS}")
        sys.exit(1)

    # ── Build config ─────────────────────────────────────────────────
    config = get_base_config()
    set_loss_combo(config, combo)

    if args.infer_gpu is not None:
        config.INFER_GPU_ID = args.infer_gpu
    if args.infer_gpu_fb is not None:
        config.INFER_GPU_FB = args.infer_gpu_fb
    # train_gpu was already applied to CUDA_VISIBLE_DEVICES at module load

    if args.sanity:
        config.EPOCHS           = 2
        config.SAVE_CHECKPOINTS = False
        config.EARLY_STOPPING   = False
        config.N_PATCHES        = 2
        config.VAL_N_PATCHES    = 2
        config.BATCH_SIZE       = 4
        config.NUM_WORKERS      = 4
        print("\n  🩺 SANITY MODE — 2 epochs, small batches\n")

    folds_to_run = list(range(N_FOLDS)) if args.fold < 0 else [args.fold]

    # ── Banner ───────────────────────────────────────────────────────
    weights  = LOSS_COMBINATIONS[combo]
    w_str    = "  ".join(f"{k}×{v:.1f}" for k, v in weights.items())
    n_runs   = len(folds_to_run)
    print("\n" + "=" * 76)
    print(f"  STROKE ABLATION — LOSS FUNCTION STUDY  (10-Fold CV)")
    print(f"  Loss combo     : {combo}  [{w_str}]")
    print(f"  Folds to run   : {folds_to_run}  ({n_runs} run(s))")
    print(f"  Output root    : {config.OUTPUT_BASE}/{combo}/")
    print(f"  Train GPU      : {os.environ.get('CUDA_VISIBLE_DEVICES','?')}")
    print(f"  Infer GPU      : {config.INFER_GPU_ID}"
          f"  (fb={config.INFER_GPU_FB})")
    print(f"  Epochs         : {config.EPOCHS}"
          f"  Batch: {config.BATCH_SIZE}  Workers: {config.NUM_WORKERS}")
    print("=" * 76)

    # ── Build sequential chunks ONCE ─────────────────────────────────
    chunks, total_n = make_sequential_chunks(
        config.DATASET_CSV, n_folds=N_FOLDS)

    # ── compile_only mode: just rebuild summary from existing JSONs ──
    if args.compile_only:
        print("\n  compile_only mode — reading existing JSON files …")
        summaries = []
        for fold_k in folds_to_run:
            set_fold_output_dir(config, fold_k)
            tj = Path(config.OUTPUT_DIR) / "training_summary.json"
            if tj.exists():
                with open(str(tj)) as f:
                    summaries.append(json.load(f))
            else:
                print(f"  ⚠  No training_summary.json for fold {fold_k:02d}")
        if summaries:
            _write_combo_summary(summaries, config)
        return

    # ── Main training loop ────────────────────────────────────────────
    all_summaries   = []
    inference_procs = []
    wall_start      = time.time()
    run_number      = 0

    for fold_k in folds_to_run:
        run_number += 1
        (train_df, val_df, test_df,
         test_idx, val_idx, train_idxs) = get_fold_dataframes(
            chunks, fold_k, N_FOLDS)

        train_adcs, train_dwis, train_masks = paths_from_df(train_df)
        val_adcs,   val_dwis,   val_masks   = paths_from_df(val_df)

        set_fold_output_dir(config, fold_k)

        print_fold_banner(fold_k, combo, test_idx, val_idx,
                          train_idxs, len(train_adcs),
                          len(val_adcs), len(test_df))
        print_ablation_config(
            config, fold_k,
            len(train_adcs), len(val_adcs), len(test_df),
            test_idx, val_idx, train_idxs,
        )
        print(f"\n  ▶  Run {run_number}/{n_runs}"
              f"  |  Fold {fold_k:02d}"
              f"  |  Loss: {combo}\n")

        # Save split CSV (inference scripts read this)
        split_csv = save_split_csv(
            train_df, val_df, test_df, fold_k, config.OUTPUT_DIR)

        # ── Train ────────────────────────────────────────────────────
        try:
            trainer = AblationTrainer(config)
            history, best_score = trainer.train(
                train_adcs, train_dwis, train_masks,
                val_adcs,   val_dwis,   val_masks,
            )
        except Exception:
            print(f"\n  ❌ Training FAILED — fold {fold_k:02d}  combo={combo}")
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
            continue

        # ── Save per-fold training summary JSON ───────────────────────
        summary = {
            "loss_combo":         combo,
            "fold":               fold_k,
            "test_chunk_idx":     test_idx,
            "val_chunk_idx":      val_idx,
            "model_id":           config.MODEL_ID,
            "best_ema_val_score": float(best_score),
            "final_val_dice":     float(history["val_dice"][-1])
                                  if history["val_dice"] else 0.0,
            "final_val_missed":   float(history["val_missed_rate"][-1])
                                  if history["val_missed_rate"] else 0.0,
            "best_val_dice":      float(max(history["val_dice"]))
                                  if history["val_dice"] else 0.0,
            "total_epochs":       len(history["train_loss"]),
            "n_train":            len(train_adcs),
            "n_val":              len(val_adcs),
            "n_test":             len(test_df),
            "split_csv":          split_csv,
            # placeholders — filled after inference completes
            "test_dice":          float("nan"),
            "test_detection_rate": float("nan"),
            "test_vol_err":       float("nan"),
            "best_threshold":     float("nan"),
        }
        summary_path = Path(config.OUTPUT_DIR) / "training_summary.json"
        with open(str(summary_path), "w") as f:
            json.dump(summary, f, indent=2)
        all_summaries.append(summary)

        # ── Spawn inference (non-blocking) ────────────────────────────
        if not args.sanity and not args.no_infer:
            p1 = spawn_infer_metrics(config, split_csv)
            p2 = spawn_infer_visual(config, split_csv)
            inference_procs.append((fold_k, p1, "metrics"))
            inference_procs.append((fold_k, p2, "visual"))

        # ── Free GPU memory ───────────────────────────────────────────
        del trainer
        torch.cuda.empty_cache()
        gc.collect()

    # ── Wait for inference processes ──────────────────────────────────
    if inference_procs:
        print(f"\n  ⏳ Waiting for {len(inference_procs)} inference process(es)…")
        for fold_k, proc, kind in inference_procs:
            proc.wait()
            status = "✅" if proc.returncode == 0 else "❌"
            print(f"     {status} fold {fold_k:02d}  {kind:<8}"
                  f"  PID={proc.pid}  exit={proc.returncode}")

    # ── Enrich summaries with inference metrics ─────────────────────
    for s in all_summaries:
        fold_k  = s["fold"]
        set_fold_output_dir(config, fold_k)
        infer_j = _read_inference_json(config.OUTPUT_DIR)

        s["test_dice"]          = infer_j.get("best_mean_dice",   float("nan"))
        s["best_threshold"]     = infer_j.get("best_threshold",   float("nan"))

        # Best detection rate (at best-dice threshold)
        thresh_table = infer_j.get("threshold_table", [])
        if thresh_table:
            best_row = max(thresh_table, key=lambda r: r.get("mean_dice", 0))
            s["test_detection_rate"] = best_row.get("mean_detection", float("nan"))
        else:
            s["test_detection_rate"] = float("nan")

        # Volume error from results CSV
        ve_mean, ve_std = _compute_volume_error(config.OUTPUT_DIR)
        s["test_vol_err"] = ve_mean

        # Update the JSON on disk with the enriched data
        set_fold_output_dir(config, fold_k)
        summary_path = Path(config.OUTPUT_DIR) / "training_summary.json"
        with open(str(summary_path), "w") as f:
            json.dump(s, f, indent=2)

    # ── Write combo summary ───────────────────────────────────────────
    if all_summaries:
        _write_combo_summary(all_summaries, config)

    # ── Per-fold detail table ──────────────────────────────────────────
    if all_summaries:
        w = 110
        print(f"\n{'='*w}")
        print(f"  FOLD DETAIL — Loss: {combo}")
        print(f"{'='*w}")
        print(
            f"  {'Fold':>5} │ {'BestEMA':>9} │ {'ValDice':>9} │"
            f" {'TestDice':>9} │ {'DetRate':>9} │ {'VolErr':>8} │"
            f" {'BestThr':>7} │ {'Epochs':>6}"
        )
        print(f"  {'─'*100}")
        for s in sorted(all_summaries, key=lambda x: x["fold"]):
            print(
                f"  {int(s['fold']):>5d} │"
                f" {s['best_ema_val_score']:>9.4f} │"
                f" {s['final_val_dice']:>9.4f} │"
                f" {_fmt(s['test_dice']):>9} │"
                f" {_fmt(s['test_detection_rate']):>9} │"
                f" {_fmt(s['test_vol_err']):>8} │"
                f" {_fmt(s['best_threshold']):>7} │"
                f" {int(s['total_epochs']):>6d}"
            )
        print(f"{'='*w}")

    # ── Wall time ──────────────────────────────────────────────────────
    elapsed = (time.time() - wall_start) / 60.0
    print(f"\n  ✅ COMPLETE  {run_number} fold(s) finished  "
          f"wall time = {elapsed:.1f} min\n")


def _fmt(v, decimals: int = 4) -> str:
    """Format float or nan for table display."""
    try:
        return f"{float(v):.{decimals}f}"
    except (TypeError, ValueError):
        return "  nan "


if __name__ == "__main__":
    main()
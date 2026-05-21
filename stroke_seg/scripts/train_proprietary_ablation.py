#!/usr/bin/env python3
"""
10-fold proprietary loss ablation with PyTorch Lightning.

Example:
  python scripts/train_proprietary_ablation.py --loss D+T --fold 0 --gpu 0
  python scripts/train_proprietary_ablation.py --loss F+S --sanity
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stroke_seg.config.proprietary import PROPRIETARY_LOSS_COMBINATIONS, normalize_loss_combo
from stroke_seg.config.yaml_loader import load_proprietary_ablation_config
from stroke_seg.train.runner import fit_stroke

DEFAULT_CONFIG = ROOT / "configs" / "proprietary" / "ablation.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Proprietary 10-fold ablation (Lightning)")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="YAML experiment config")
    p.add_argument("--loss", required=True, help="e.g. D+T, F+S, D+T+F")
    p.add_argument("--fold", type=int, default=None, help="0-9; omit to run all folds")
    p.add_argument("--gpu", type=str, default=None)
    p.add_argument("--sanity", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    combo = normalize_loss_combo(args.loss)
    weights = PROPRIETARY_LOSS_COMBINATIONS[combo]
    folds = [args.fold] if args.fold is not None else list(range(10))

    for fold in folds:
        cfg = load_proprietary_ablation_config(args.config)
        cfg.set_loss_combo(combo)
        cfg.set_fold(fold)
        cfg.train.loss_combo = combo
        if args.sanity:
            cfg.train.max_epochs = 2
            cfg.data.n_patches = 2
            cfg.train.batch_size = 4
        print(f"\n=== {combo} fold {fold} ===")
        fit_stroke(cfg.data, cfg.train, cfg.model, loss_weights=weights, fold_index=fold, gpus=args.gpu)


if __name__ == "__main__":
    main()

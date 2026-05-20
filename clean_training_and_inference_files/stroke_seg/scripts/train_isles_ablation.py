#!/usr/bin/env python3
"""
ISLES-2022 single-split loss ablation (FSD, DTS, DTF, TFS) with PyTorch Lightning.

Example:
  python scripts/train_isles_ablation.py --loss FSD --gpu 0
  python scripts/train_isles_ablation.py --loss DTS --refresh_manifest
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stroke_seg.config.isles import ISLES_LOSS_COMBINATIONS, normalize_isles_loss_combo
from stroke_seg.config.yaml_loader import load_isles_ablation_config
from stroke_seg.train.runner import fit_stroke

DEFAULT_CONFIG = ROOT / "configs" / "isles" / "ablation.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ISLES-2022 ablation (Lightning)")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="YAML experiment config")
    p.add_argument("--loss", required=True, choices=list(ISLES_LOSS_COMBINATIONS.keys()))
    p.add_argument("--gpu", type=str, default=None)
    p.add_argument("--sanity", action="store_true")
    p.add_argument("--refresh_manifest", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    combo = normalize_isles_loss_combo(args.loss)
    cfg = load_isles_ablation_config(args.config)
    cfg.set_loss_combo(combo)
    weights = ISLES_LOSS_COMBINATIONS[combo]

    if args.sanity:
        cfg.train.max_epochs = 2
        cfg.data.n_patches = 2
        cfg.train.batch_size = 4

    print(f"\n=== ISLES ablation {combo} ===")
    fit_stroke(
        cfg.data,
        cfg.train,
        cfg.model,
        loss_weights=weights,
        refresh_isles_manifest=args.refresh_manifest,
        gpus=args.gpu,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Train proprietary size-penalty threshold sweep (5 models) with PyTorch Lightning.

Example:
  set STROKE_PROJECT_ROOT=C:\\data\\stroke
  python scripts/train_proprietary_sweep.py --model_id 1 --gpu 0
  python scripts/train_proprietary_sweep.py --sanity
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stroke_seg.config.proprietary import ProprietarySweepConfig
from stroke_seg.config.yaml_loader import load_proprietary_sweep_config
from stroke_seg.train.runner import fit_stroke

DEFAULT_CONFIG = ROOT / "configs" / "proprietary" / "sweep.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Proprietary sweep training (Lightning)")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="YAML experiment config")
    p.add_argument("--model_id", type=int, default=0, help="1-5 for single model, 0 for all")
    p.add_argument("--gpu", type=str, default=None, help="CUDA_VISIBLE_DEVICES")
    p.add_argument("--sanity", action="store_true")
    p.add_argument("--no_infer", action="store_true")
    return p.parse_args()


def apply_sanity(cfg: ProprietarySweepConfig) -> None:
    cfg.train.max_epochs = 2
    cfg.data.n_patches = 2
    cfg.data.val_n_patches = 2
    cfg.train.batch_size = 4
    cfg.train.num_workers = 4
    cfg.train.early_stopping = False


def spawn_inference(cfg: ProprietarySweepConfig, split_csv: Path) -> subprocess.Popen | None:
    script = ROOT / "scripts" / "infer_visual.py"
    cmd = [
        sys.executable,
        str(script),
        "--dataset",
        "proprietary",
        "--model_dir",
        str(cfg.train.output_dir),
        "--split_csv",
        str(split_csv),
        "--model_id",
        str(cfg.model_id),
        "--size_threshold",
        str(cfg.train.size_threshold),
        "--split",
        "test",
        "--gpu",
        cfg.train.infer_gpu_id,
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cfg.train.infer_gpu_id
    return subprocess.Popen(
        cmd,
        env=env,
        stdout=open(Path(cfg.train.output_dir) / "inference_stdout.log", "w"),
        stderr=open(Path(cfg.train.output_dir) / "inference_stderr.log", "w"),
    )


def main() -> None:
    args = parse_args()
    loaded = load_proprietary_sweep_config(
        args.config,
        model_id=args.model_id if args.model_id > 0 else None,
    )
    configs = loaded if isinstance(loaded, list) else [loaded]

    procs = []
    for cfg in configs:
        if args.sanity:
            apply_sanity(cfg)
        print(f"\n=== Model {cfg.model_id} Ts={cfg.train.size_threshold} ===")
        fit_stroke(cfg.data, cfg.train, cfg.model, gpus=args.gpu)
        split_csv = Path(cfg.train.output_dir) / "split_info.csv"
        if not args.sanity and not args.no_infer and split_csv.exists():
            procs.append(spawn_inference(cfg, split_csv))

    for proc in procs:
        proc.wait()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Threshold sweep + slice visualisation inference."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stroke inference — threshold sweep + slice vis")
    p.add_argument("--dataset", choices=["proprietary", "isles"], required=True)
    p.add_argument("--model_dir", required=True)
    p.add_argument("--split_csv", required=True)
    p.add_argument("--model_id", type=int, default=1)
    p.add_argument("--size_threshold", type=int, default=200)
    p.add_argument("--split", default="test")
    p.add_argument("--gpu", default="0")
    p.add_argument("--no_slice_vis", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    if args.dataset == "isles":
        from stroke_seg.inference.visual_isles import run_inference
    else:
        from stroke_seg.inference.visual_proprietary import run_inference

    ns = argparse.Namespace(
        model_dir=args.model_dir,
        split_csv=args.split_csv,
        split=args.split,
        model_id=args.model_id,
        size_threshold=args.size_threshold,
        gpu_id=args.gpu,
        no_tta=False,
        no_slice_vis=args.no_slice_vis,
    )
    run_inference(ns)


if __name__ == "__main__":
    main()

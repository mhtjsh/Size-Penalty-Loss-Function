#!/usr/bin/env python3
"""
verify_normalization_fix.py
===========================
Standalone verification script that checks the padding-aware normalization
fix is working correctly. Tests:

1. Raw data shape and value range (Z-normalized by process_dataset.py)
2. Padding detection accuracy
3. Old vs new normalization comparison — shows the bug
4. Dataset __getitem__ output validation
5. Full volume forward pass through the model (optional)

Usage:
    python3 verify_normalization_fix.py
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import sys
import numpy as np
import torch
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config_t1_loss_fxn_ablation import get_base_config, set_loss_combo
from train_t1_loss_fxn_ablation import (
    T1Dataset,
    build_t1_manifest,
    make_standard_split,
    paths_from_df,
    build_model,
)

W = 78

def main():
    config = get_base_config()
    set_loss_combo(config, "FSD")

    print("=" * W)
    print("  VERIFICATION: Padding-Aware Normalization Fix")
    print("=" * W)

    # Build manifest and split
    df = build_t1_manifest(config)
    train_df, val_df, test_df, _ = make_standard_split(df, config, config.OUTPUT_DIR)
    train_t1ws, train_masks = paths_from_df(train_df)

    n_check = min(10, len(train_t1ws))
    errors = []
    all_ok = True

    print(f"\n  Checking {n_check} samples from training set...\n")

    for i in range(n_check):
        t1w_path = train_t1ws[i]
        mask_path = train_masks[i]
        name = Path(t1w_path).parent.name

        t1w = np.load(t1w_path).astype(np.float32)
        mask = np.load(mask_path).astype(np.float32)

        # ── Test 1: Raw data checks ──
        print(f"  [{i+1}/{n_check}] {name}")
        print(f"    Raw T1w : shape={t1w.shape}  range=[{t1w.min():.3f}, {t1w.max():.3f}]  "
              f"mean={t1w.mean():.4f}  std={t1w.std():.4f}")
        print(f"    Raw Mask: shape={mask.shape}  sum={mask.sum():.0f}")

        assert t1w.shape == (188, 256, 256), f"T1w shape {t1w.shape} != (188, 256, 256)"
        assert mask.shape[1:] == (256, 256), f"Mask spatial {mask.shape[1:]} != (256, 256)"

        # ── Test 2: Padding detection ──
        n_real = T1Dataset._detect_real_slices(t1w)
        n_padded = 188 - n_real
        print(f"    Detected: {n_real} real slices, {n_padded} padded slices")

        if n_padded > 0:
            pad_region = t1w[n_real:]
            pad_abs_max = np.abs(pad_region).max()
            assert pad_abs_max < 1e-6, f"Padded region not zero: max={pad_abs_max}"
            print(f"    ✅ Padded slices are zero (max_abs={pad_abs_max:.2e})")

        # ── Test 3: OLD normalization (the bug) ──
        t1w_old = t1w.copy()
        lo_old = np.percentile(t1w_old, 1)
        hi_old = np.percentile(t1w_old, 99)
        t1w_old = np.clip(t1w_old, lo_old, hi_old)
        t1w_old = (t1w_old - lo_old) / (hi_old - lo_old + 1e-8)

        if n_padded > 0:
            old_pad_mean = t1w_old[n_real:].mean()
            old_pad_max = t1w_old[n_real:].max()
            old_pad_min = t1w_old[n_real:].min()
            print(f"    OLD norm pad slices: mean={old_pad_mean:.4f}  "
                  f"range=[{old_pad_min:.4f}, {old_pad_max:.4f}]")
            if old_pad_mean > 0.3:
                print(f"    🚨 BUG CONFIRMED: Old normalization makes padding ~{old_pad_mean:.2f} "
                      f"(should be 0.0, looks like tissue!)")

        # ── Test 4: NEW normalization (the fix) ──
        t1w_new = t1w.copy()
        real = t1w_new[:n_real]
        lo_new = np.percentile(real, 1)
        hi_new = np.percentile(real, 99)
        real = np.clip(real, lo_new, hi_new)
        real = (real - lo_new) / (hi_new - lo_new + 1e-8)
        t1w_new[:n_real] = real
        t1w_new[n_real:] = 0.0

        new_real_min = t1w_new[:n_real].min()
        new_real_max = t1w_new[:n_real].max()
        new_real_mean = t1w_new[:n_real].mean()
        new_pad_max = np.abs(t1w_new[n_real:]).max() if n_padded > 0 else 0.0

        print(f"    NEW norm real slices: range=[{new_real_min:.4f}, {new_real_max:.4f}]  "
              f"mean={new_real_mean:.4f}")
        print(f"    NEW norm pad slices: max_abs={new_pad_max:.2e}")

        assert new_real_max <= 1.0 + 1e-5, f"New norm max {new_real_max} > 1.0"
        assert new_real_min >= -1e-5, f"New norm min {new_real_min} < 0.0"
        assert new_pad_max < 1e-7, f"New norm pad not zero: {new_pad_max}"
        print(f"    ✅ NEW normalization correct: real in [0,1], padding at 0.0")
        print()

    # ── Test 5: Dataset __getitem__ end-to-end ──
    print("─" * W)
    print("  Testing T1Dataset.__getitem__ with augment=False...")
    ds = T1Dataset(
        train_t1ws[:3], train_masks[:3],
        augment=False, config=config,
        patch_size=config.PATCH_SIZE,
        pos_ratio=0.7, n_patches=2,
    )
    for j in range(min(6, len(ds))):
        sample = ds[j]
        img = sample["image"]
        lbl = sample["label"]
        img_min, img_max = img.min().item(), img.max().item()
        img_mean = img.mean().item()
        lbl_sum = lbl.sum().item()
        status = "✅" if 0.0 - 1e-5 <= img_min and img_max <= 1.0 + 1e-5 else "❌"
        print(f"    sample[{j}]: image=[{img_min:.4f}, {img_max:.4f}] mean={img_mean:.4f}  "
              f"label_sum={lbl_sum:.0f}  {status}")
        assert img_min >= -1e-5, f"Image min {img_min} < 0"
        assert img_max <= 1.0 + 1e-5, f"Image max {img_max} > 1"

    # ── Test 6: Dataset __getitem__ with augment=True ──
    print("\n  Testing T1Dataset.__getitem__ with augment=True...")
    ds_aug = T1Dataset(
        train_t1ws[:3], train_masks[:3],
        augment=True, config=config,
        patch_size=config.PATCH_SIZE,
        pos_ratio=0.7, n_patches=2,
    )
    for j in range(min(6, len(ds_aug))):
        sample = ds_aug[j]
        img = sample["image"]
        lbl = sample["label"]
        img_min, img_max = img.min().item(), img.max().item()
        img_mean = img.mean().item()
        lbl_sum = lbl.sum().item()
        status = "✅" if 0.0 - 1e-5 <= img_min and img_max <= 1.0 + 1e-5 else "❌"
        print(f"    sample[{j}]: image=[{img_min:.4f}, {img_max:.4f}] mean={img_mean:.4f}  "
              f"label_sum={lbl_sum:.0f}  {status}")
        assert img_min >= -1e-5, f"Augmented image min {img_min} < 0"
        assert img_max <= 1.0 + 1e-5, f"Augmented image max {img_max} > 1"

    # ── Test 7: Quick forward pass through model ──
    print("\n  Testing model forward pass on a sample patch...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    model.eval()

    sample = ds[0]
    x = sample["image"].unsqueeze(0).to(device)  # (1, 1, D, H, W)
    y = sample["label"].unsqueeze(0).to(device)

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=True):
            logits, pred = model(x)

    print(f"    Input:  shape={x.shape}  range=[{x.min():.4f}, {x.max():.4f}]")
    print(f"    Logits: shape={logits.shape}  range=[{logits.min():.4f}, {logits.max():.4f}]")
    print(f"    Pred:   shape={pred.shape}  range=[{pred.min():.4f}, {pred.max():.4f}]")
    print(f"    Label:  shape={y.shape}  sum={y.sum():.0f}")

    # Pred should be sigmoid output in [0, 1]
    assert pred.min() >= 0.0 and pred.max() <= 1.0, "Pred not in [0, 1]!"
    # Logits should NOT be all the same value (model not collapsed)
    logits_std = logits.std().item()
    print(f"    Logits std: {logits_std:.6f}  (>0 means model is not collapsed)")
    if logits_std < 1e-6:
        print("    ⚠️  WARNING: Logits have near-zero std (model may be in degenerate state)")
    else:
        print(f"    ✅ Model forward pass OK")

    # ── Final Summary ──
    print("\n" + "=" * W)
    print("  ✅ ALL VERIFICATION CHECKS PASSED")
    print("=" * W)


if __name__ == "__main__":
    main()

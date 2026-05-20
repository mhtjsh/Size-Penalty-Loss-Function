"""Reproducible dataset splits and ISLES manifest builder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stroke_seg.config.base import DataConfig


def split_dataset(
    csv_path: str,
    data: DataConfig,
    output_dir: str | None = None,
) -> dict[str, tuple[list[str], list[str], list[str]]]:
    df = pd.read_csv(csv_path)
    n = len(df)
    idx = np.random.RandomState(data.seed).permutation(n)

    n_train = int(n * data.train_ratio)
    n_val = int(n * data.val_ratio)

    split_labels = [""] * n
    for i in idx[:n_train]:
        split_labels[i] = "train"
    for i in idx[n_train : n_train + n_val]:
        split_labels[i] = "val"
    for i in idx[n_train + n_val :]:
        split_labels[i] = "test"

    df["split"] = split_labels
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        df.to_csv(str(Path(output_dir) / "split_info.csv"), index=False)

    subs: dict[str, tuple[list[str], list[str], list[str]]] = {}
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp].reset_index(drop=True)
        subs[sp] = (sub["adc"].tolist(), sub["dwi"].tolist(), sub["mask"].tolist())
    print(
        f"  Split — train:{len(subs['train'][0])}  "
        f"val:{len(subs['val'][0])}  test:{len(subs['test'][0])}"
    )
    return subs


def make_sequential_chunks(df: pd.DataFrame, n_folds: int) -> list[pd.DataFrame]:
    return [pd.DataFrame(chunk) for chunk in np.array_split(df, n_folds)]


def get_fold_dataframes(
    df: pd.DataFrame,
    fold_k: int,
    n_folds: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    chunks = make_sequential_chunks(df, n_folds)
    test_chunk = chunks[(fold_k - 1) % n_folds]
    val_chunk = chunks[(fold_k - 2) % n_folds]
    train_chunks = [c for i, c in enumerate(chunks) if i not in {(fold_k - 1) % n_folds, (fold_k - 2) % n_folds}]
    train_df = pd.concat(train_chunks, ignore_index=True)
    return train_df.reset_index(drop=True), val_chunk.reset_index(drop=True), test_chunk.reset_index(drop=True)


def build_isles_manifest(
    isles_root: str,
    dataset_csv: str,
    refresh: bool = False,
) -> pd.DataFrame:
    csv_path = Path(dataset_csv)
    if csv_path.exists() and not refresh:
        df = pd.read_csv(str(csv_path))
        if {"subject", "adc", "dwi", "mask"}.issubset(df.columns):
            return df.sort_values("subject").reset_index(drop=True)

    root = Path(isles_root)
    deriv = root / "derivatives"
    if not root.exists():
        raise FileNotFoundError(f"ISLES root not found: {root}")
    if not deriv.exists():
        raise FileNotFoundError(f"ISLES derivatives folder not found: {deriv}")

    rows = []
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

    if not rows:
        raise RuntimeError(f"No paired ADC/DWI/mask samples found under {root}")

    df = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(str(csv_path), index=False)
    print(f"  Manifest written: {csv_path} ({len(df)} paired samples)")
    return df

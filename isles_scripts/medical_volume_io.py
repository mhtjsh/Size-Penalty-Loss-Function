"""
Small volume-loading helpers shared by the ISLES-2022 training entry point
and the existing inference scripts.

The original project stores volumes as NumPy arrays in (D, H, W).  ISLES-2022
stores NIfTI files as (X, Y, Z), so NIfTI volumes are converted to (Z, X, Y)
to preserve the training/inference tensor convention.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


def is_nifti_path(path: str | Path) -> bool:
    name = str(path).lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


def fit_volume_to_shape_dhw(
    volume: np.ndarray,
    target_shape: Iterable[int] | None,
    pad_value: float = 0.0,
    crop_from: str = "end",
) -> np.ndarray:
    """
    Crop edge voxels and zero-pad trailing voxels so shape becomes target_shape
    in (D, H, W).  For ISLES masks with 73 slices and target depth 72, the
    default removes the final Z/depth slice.  Set crop_from="start" to remove
    the first slice instead, or "center" for symmetric center-cropping.
    """
    if target_shape is None:
        return volume

    target = tuple(int(x) for x in target_shape)
    if len(target) != 3:
        raise ValueError(f"target_shape must have 3 values, got {target}")
    if crop_from not in {"start", "end", "center"}:
        raise ValueError("crop_from must be one of: start, end, center")

    out = volume
    for axis, size in enumerate(target):
        if out.shape[axis] > size:
            extra = out.shape[axis] - size
            if crop_from == "start":
                start = extra
            elif crop_from == "center":
                start = extra // 2
            else:
                start = 0
            slices = [slice(None)] * out.ndim
            slices[axis] = slice(start, start + size)
            out = out[tuple(slices)]

    pad_width = []
    for axis, size in enumerate(target):
        deficit = max(0, size - out.shape[axis])
        pad_width.append((0, deficit))
    if any(pad for _, pad in pad_width):
        out = np.pad(out, pad_width, mode="constant", constant_values=pad_value)

    return out


def load_volume_dhw(
    path: str | Path,
    *,
    target_shape: Iterable[int] | None = None,
    is_mask: bool = False,
    crop_from: str = "end",
) -> np.ndarray:
    """
    Load .npy or .nii/.nii.gz into float32 (D, H, W).

    NumPy inputs are assumed to already be stored as (D, H, W).  NIfTI inputs
    are read as (X, Y, Z) and moved to (Z, X, Y), matching the rest of this
    codebase.
    """
    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(str(path)).astype(np.float32)
    elif is_nifti_path(path):
        try:
            import nibabel as nib
        except ImportError as exc:
            raise ImportError(
                "nibabel is required for NIfTI input. Run with the same "
                "environment used for the existing training scripts "
                "(python3.10 in this workspace has nibabel installed)."
            ) from exc

        img = nib.load(str(path))
        arr = img.get_fdata(dtype=np.float32)
        arr = np.asarray(arr, dtype=np.float32)
        arr = np.squeeze(arr)
        if arr.ndim == 4:
            arr = arr[..., 0]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D volume at {path}, got shape {arr.shape}")
        arr = np.moveaxis(arr, -1, 0)
    else:
        raise ValueError(f"Unsupported volume format: {path}")

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volume at {path}, got shape {arr.shape}")

    arr = fit_volume_to_shape_dhw(
        arr.astype(np.float32),
        target_shape,
        crop_from=crop_from,
    )
    if is_mask:
        arr = (arr > 0).astype(np.float32)
    return arr

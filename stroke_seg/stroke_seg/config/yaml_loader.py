"""Load experiment YAML files into config dataclasses."""

from __future__ import annotations

import os
import re
from dataclasses import is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import yaml

from stroke_seg.config.base import DataConfig, ModelConfig, TrainConfig, project_root
from stroke_seg.config.isles import ISLESAblationConfig
from stroke_seg.config.proprietary import ProprietaryAblationConfig, ProprietarySweepConfig

T = TypeVar("T")

_ENV_PATTERN = re.compile(r"\$\{([^}:]+)(?::([^}]*))?\}")


def _expand_string(value: str, env: dict[str, str]) -> str:
    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        default = match.group(2)
        if key == "PROJECT_ROOT" or key == "STROKE_PROJECT_ROOT":
            return env.get("PROJECT_ROOT", default or str(project_root()))
        return env.get(key, default if default is not None else match.group(0))

    return _ENV_PATTERN.sub(repl, value)


def _expand_value(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _expand_string(value, env)
    if isinstance(value, list):
        return [_expand_value(v, env) for v in value]
    if isinstance(value, dict):
        return {k: _expand_value(v, env) for k, v in value.items()}
    return value


def load_yaml_dict(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    env = {
        "PROJECT_ROOT": str(project_root()),
        "STROKE_PROJECT_ROOT": str(project_root()),
    }
    env.update({k: v for k, v in os.environ.items()})
    return _expand_value(raw, env)


def _merge_dataclass(obj: T, updates: dict[str, Any]) -> T:
    for key, value in updates.items():
        if not hasattr(obj, key):
            continue
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge_dataclass(current, value)
        elif key == "patch_size" or key == "patch_size_small":
            setattr(obj, key, tuple(value))
        else:
            setattr(obj, key, value)
    return obj


def _tuple_lists(data: dict[str, Any]) -> dict[str, Any]:
    """Convert patch_size lists to tuples inside nested dicts."""
    out = {}
    for k, v in data.items():
        if isinstance(v, dict):
            out[k] = _tuple_lists(v)
        elif k in {"patch_size", "patch_size_small"} and isinstance(v, list):
            out[k] = tuple(v)
        else:
            out[k] = v
    return out


def load_proprietary_sweep_config(
    yaml_path: str | Path,
    model_id: int | None = None,
) -> ProprietarySweepConfig | list[ProprietarySweepConfig]:
    doc = _tuple_lists(load_yaml_dict(yaml_path))
    sweep_meta = doc.pop("sweep", {})
    cfg = ProprietarySweepConfig()
    _merge_dataclass(cfg.data, doc.get("data", {}))
    _merge_dataclass(cfg.model, doc.get("model", {}))
    _merge_dataclass(cfg.train, doc.get("train", {}))

    order = sweep_meta.get("order", [3, 4, 5, 1, 2])
    models = {m["model_id"]: m for m in sweep_meta.get("models", [])}

    def _one(mid: int) -> ProprietarySweepConfig:
        c = ProprietarySweepConfig()
        _merge_dataclass(c.data, doc.get("data", {}))
        _merge_dataclass(c.model, doc.get("model", {}))
        _merge_dataclass(c.train, doc.get("train", {}))
        c.apply_model_id(mid)
        if mid in models:
            overrides = models[mid]
            if "size_threshold" in overrides:
                c.train.size_threshold = overrides["size_threshold"]
            if "output_dir" in overrides:
                c.train.output_dir = overrides["output_dir"]
            if "model_name" in overrides:
                c.model_name = overrides["model_name"]
        return c

    if model_id is not None and model_id > 0:
        return _one(model_id)
    return [_one(mid) for mid in order]


def load_proprietary_ablation_config(yaml_path: str | Path) -> ProprietaryAblationConfig:
    doc = _tuple_lists(load_yaml_dict(yaml_path))
    cfg = ProprietaryAblationConfig()
    _merge_dataclass(cfg.data, doc.get("data", {}))
    _merge_dataclass(cfg.model, doc.get("model", {}))
    _merge_dataclass(cfg.train, doc.get("train", {}))
    if "output_base" in doc:
        cfg.output_base = doc["output_base"]
    return cfg


def load_isles_ablation_config(yaml_path: str | Path) -> ISLESAblationConfig:
    doc = _tuple_lists(load_yaml_dict(yaml_path))
    cfg = ISLESAblationConfig()
    _merge_dataclass(cfg.data, doc.get("data", {}))
    _merge_dataclass(cfg.model, doc.get("model", {}))
    _merge_dataclass(cfg.train, doc.get("train", {}))
    if "output_base" in doc:
        cfg.output_base = doc["output_base"]
    return cfg

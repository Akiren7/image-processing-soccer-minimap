"""Config loading. Paths are resolved relative to the repository root so the
same code runs locally and in a fresh Colab clone."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(name_or_path: str | Path) -> dict:
    """Load `configs/<name>.yaml` (or an explicit path)."""
    p = Path(name_or_path)
    if not p.suffix:
        p = REPO_ROOT / "configs" / f"{p}.yaml"
    elif not p.is_absolute():
        p = REPO_ROOT / p
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge_config(base: dict, overrides: dict | None) -> dict:
    """Copy of `base` updated with `overrides`: nested dicts are merged, other values replaced
    (e.g. the tabletop demo overrides a few M1 parameters of configs/calibration.yaml)."""
    out = copy.deepcopy(base)
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_config(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out

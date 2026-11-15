"""Config loading. Paths are resolved relative to the repository root so the
same code runs locally and in a fresh Colab clone."""
from __future__ import annotations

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

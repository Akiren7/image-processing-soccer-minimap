"""Unicode-safe image I/O.

cv2.imread / cv2.imwrite silently fail on Windows when the path contains
non-ASCII characters (e.g. a Turkish user folder like C:\\Users\\Öğrenci). Always use these
helpers instead; they behave identically on Linux / Colab.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise IOError(f"could not decode image: {path}")
    return img


def imwrite(path: str | Path, img: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"could not encode image for: {path}")
    buf.tofile(str(path))

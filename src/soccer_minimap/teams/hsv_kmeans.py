"""Team assignment T1: colour histogram of the shirt region + k-means (k = 2).

For each person box the upper body (shirt) region is cut out, grass-coloured pixels are
removed with the same HSV range as the pitch mask, and a normalised hue-saturation histogram
is computed (cv2.calcHist). k-means with two clusters on the histograms of a clip gives two
colour groups = two teams. Referees and goalkeepers wear other colours; with the
off-the-shelf detector they cannot be told apart from players and simply fall into the
nearer cluster (a known limitation; the fine-tuned detector has separate classes).
Within a track the label is decided by majority vote over its frames.
Settings: configs/teams.yaml -> t1.
"""
from __future__ import annotations

import cv2
import numpy as np


def shirt_crop(img: np.ndarray, box, y_range=(0.15, 0.5), x_range=(0.25, 0.75)) -> np.ndarray | None:
    x1, y1, x2, y2 = map(float, box)
    w, h = x2 - x1, y2 - y1
    a, b = int(round(y1 + y_range[0] * h)), int(round(y1 + y_range[1] * h))
    c, d = int(round(x1 + x_range[0] * w)), int(round(x1 + x_range[1] * w))
    a, c = max(a, 0), max(c, 0)
    b, d = min(b, img.shape[0]), min(d, img.shape[1])
    if b - a < 3 or d - c < 2:
        return None
    return img[a:b, c:d]


def colour_feature(crop: np.ndarray, grass_low, grass_high, h_bins: int = 16, s_bins: int = 4,
                   min_pixels: int = 12) -> np.ndarray | None:
    """Normalised H-S histogram (h_bins * s_bins) of the non-grass pixels, plus the share of
    dark and bright (low-saturation) pixels, which hue alone cannot describe (black / white kits)."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    keep = cv2.bitwise_not(cv2.inRange(hsv, np.array(grass_low, np.uint8), np.array(grass_high, np.uint8)))
    if cv2.countNonZero(keep) < min_pixels:
        return None
    hist = cv2.calcHist([hsv], [0, 1], keep, [h_bins, s_bins], [0, 180, 0, 256]).ravel()
    v = hsv[..., 2][keep > 0].astype(float)
    s = hsv[..., 1][keep > 0].astype(float)
    extra = np.array([np.mean(v < 60), np.mean((s < 50) & (v > 150))])
    f = np.concatenate([hist / max(hist.sum(), 1.0), extra])
    return f.astype(np.float32)


def fit_teams(features: np.ndarray, seed: int = 0):
    """k-means (k = 2) on the colour features. Returns the fitted model."""
    from sklearn.cluster import KMeans

    return KMeans(n_clusters=2, n_init=10, random_state=seed).fit(np.asarray(features))


def track_majority(track_ids, labels) -> dict:
    """{track_id: majority label} for labels in {0, 1} (ties -> label of the first frame)."""
    out = {}
    for tid in set(track_ids):
        if tid is None or tid < 0:
            continue
        l = [lab for t, lab in zip(track_ids, labels) if t == tid and lab is not None]
        if l:
            out[tid] = int(np.bincount(l, minlength=2).argmax())
    return out


def map_to_reference(pred, ref) -> tuple[dict, float]:
    """Cluster ids are arbitrary: choose the mapping {0, 1} -> reference labels that agrees
    most often. Returns (mapping, accuracy). `ref` holds e.g. "left" / "right"."""
    pairs = [(p, r) for p, r in zip(pred, ref) if p is not None and r is not None]
    if not pairs:
        return {}, float("nan")
    names = sorted({r for _, r in pairs})
    if len(names) == 1:
        names.append("__other__")
    a = {0: names[0], 1: names[1]}
    b = {0: names[1], 1: names[0]}
    acc_a = np.mean([a[p] == r for p, r in pairs])
    acc_b = np.mean([b[p] == r for p, r in pairs])
    return (a, float(acc_a)) if acc_a >= acc_b else (b, float(acc_b))

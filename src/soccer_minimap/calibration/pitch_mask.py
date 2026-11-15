"""Pitch segmentation: which pixels belong to the playing field?

Steps (each one is a separate function so it can be shown on its own):
  1. green_mask        HSV colour thresholding of grass
  2. clean_mask        morphological opening (remove small green specks, e.g. in the
                       crowd) followed by closing (bridge the thin white lines)
  3. largest_component keep the largest connected region = the field; drops green
                       advertising boards and stands
  4. fill_holes        fill holes left by players / the ball (or take the convex hull)

The mask restricts line detection to the field, so white text on advertising boards or
in the crowd does not produce false lines.
"""
from __future__ import annotations

import cv2
import numpy as np


def _ellipse(ksize: int) -> np.ndarray:
    k = max(1, int(ksize))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def green_mask(img_bgr: np.ndarray, hsv_low, hsv_high) -> np.ndarray:
    """Binary mask (0/255) of pixels whose HSV value lies inside [hsv_low, hsv_high].
    OpenCV hue is in [0, 180): grass is roughly 35-85."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(hsv_low, np.uint8), np.array(hsv_high, np.uint8))


def clean_mask(mask: np.ndarray, open_ksize: int, close_ksize: int) -> np.ndarray:
    """Opening (erosion then dilation) removes specks smaller than the kernel;
    closing (dilation then erosion) fills gaps narrower than the kernel."""
    out = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _ellipse(open_ksize))
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, _ellipse(close_ksize))


def largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == best, 255, 0).astype(np.uint8)


def fill_holes(mask: np.ndarray, mode: str = "holes") -> np.ndarray:
    """mode="holes": fill background regions that do not touch the image border.
    mode="hull": replace the region by its convex hull (the visible field is the
    perspective image of a rectangle, hence convex)."""
    if mode == "hull":
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.zeros_like(mask)
        if cnts:
            cv2.fillPoly(out, [cv2.convexHull(np.vstack(cnts))], 255)
        return out
    if mode != "holes":
        raise ValueError(f"unknown fill mode: {mode}")
    inv = (mask == 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(inv, connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    holes = ~np.isin(labels, border) & (inv > 0)
    out = mask.copy()
    out[holes] = 255
    return out


def pitch_mask(img_bgr: np.ndarray, cfg: dict, return_steps: bool = False):
    """Full segmentation with parameters from configs/calibration.yaml -> m1.pitch_mask."""
    g = green_mask(img_bgr, cfg["hsv_low"], cfg["hsv_high"])
    c = clean_mask(g, cfg["open_ksize"], cfg["close_ksize"])
    lc = largest_component(c)
    m = fill_holes(lc, cfg.get("fill_mode", "holes"))
    if return_steps:
        return m, {"green": g, "cleaned": c, "largest": lc, "filled": m}
    return m

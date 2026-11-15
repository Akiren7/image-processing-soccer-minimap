"""Pixel-level evaluation of detected line segments against annotated pitch lines.

precision = share of detected-segment pixels that lie within `tol_px` of an annotated line
recall    = share of annotated-line pixels that lie within `tol_px` of a detected segment
Both are computed on 1-pixel-wide rasterisations, so they do not depend on line width.
Annotated lines include parts hidden behind players, so recall cannot reach 1.
"""
from __future__ import annotations

import cv2
import numpy as np


def rasterize_polylines(lines, shape, scale: float = 1.0, thickness: int = 1) -> np.ndarray:
    """`lines`: dict name -> (N, 2) points (or a list of arrays), in pixels before `scale`."""
    out = np.zeros(shape[:2], np.uint8)
    polys = lines.values() if isinstance(lines, dict) else lines
    for p in polys:
        pts = np.round(np.asarray(p, float) * scale).astype(np.int32)
        if len(pts) >= 2:
            cv2.polylines(out, [pts], False, 255, thickness)
    return out


def rasterize_segments(segs: np.ndarray, shape, thickness: int = 1) -> np.ndarray:
    out = np.zeros(shape[:2], np.uint8)
    for x1, y1, x2, y2 in np.round(segs).astype(int):
        cv2.line(out, (x1, y1), (x2, y2), 255, thickness)
    return out


def line_detection_pr(segs: np.ndarray, gt_lines, shape, scale: float = 1.0, tol_px: int = 5,
                      exclude: tuple[str, ...] = ()) -> dict:
    gt = {k: v for k, v in gt_lines.items() if k not in exclude} if isinstance(gt_lines, dict) else gt_lines
    gt_thin = rasterize_polylines(gt, shape, scale) > 0
    det_thin = rasterize_segments(segs, shape) > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    gt_band = cv2.dilate(gt_thin.astype(np.uint8), k) > 0
    det_band = cv2.dilate(det_thin.astype(np.uint8), k) > 0
    n_det, n_gt = int(det_thin.sum()), int(gt_thin.sum())
    p = float((det_thin & gt_band).sum() / n_det) if n_det else 0.0
    r = float((gt_thin & det_band).sum() / n_gt) if n_gt else np.nan
    f1 = 2 * p * r / (p + r) if (p + r) > 0 and np.isfinite(r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "n_segments": int(len(segs))}

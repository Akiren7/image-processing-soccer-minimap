"""M1 - classical pitch calibration, part 1: line segment candidates.

    image -> white top-hat (inside the pitch mask) -> Canny edges -> probabilistic Hough

Part 2 (next step of the project) clusters the segments into pitch lines, intersects
them and matches the intersections to the template keypoints to estimate H.
"""
from __future__ import annotations

import cv2
import numpy as np


def resize_to_width(img: np.ndarray, width: int | None) -> tuple[np.ndarray, float]:
    """Resize keeping the aspect ratio; returns (image, scale = new / old)."""
    if not width or img.shape[1] == width:
        return img, 1.0
    s = width / img.shape[1]
    return cv2.resize(img, (width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA), s


def white_tophat(img_bgr: np.ndarray, mask: np.ndarray | None, ksize: int, mask_erode: int = 0) -> np.ndarray:
    """Bright, thin structures: tophat(I) = I - opening(I).

    Opening with a disk wider than a painted line removes the line but keeps the
    smoothly varying grass, so the difference keeps only structures narrower than the
    kernel. Large-scale brightness changes (shadows, mowing stripes) cancel out.
    Pixels outside the (optionally eroded) pitch mask are set to 0; eroding avoids the
    strong response at the boundary between grass and advertising boards.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    if mask is not None:
        m = mask
        if mask_erode > 0:
            m = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mask_erode, mask_erode)))
        th = np.where(m > 0, th, 0).astype(np.uint8)
    return th


def canny_edges(gray: np.ndarray, low: float, high: float, blur_ksize: int = 3) -> np.ndarray:
    """Gaussian smoothing + Canny (gradient, non-maximum suppression, hysteresis)."""
    if blur_ksize and blur_ksize > 1:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    return cv2.Canny(gray, low, high)


def binarize(gray: np.ndarray, thresh: float | None = None) -> np.ndarray:
    """Fixed threshold, or Otsu's threshold when `thresh` is None (alternative Hough input)."""
    if thresh is None:
        _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, b = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    return b


def hough_segments(binary: np.ndarray, rho: float, theta_deg: float, threshold: int,
                   min_line_length: float, max_line_gap: float) -> np.ndarray:
    """Probabilistic Hough transform. A line is rho = x cos(theta) + y sin(theta); each
    edge pixel votes for all (rho, theta) through it and accumulator peaks are lines.
    Returns (N, 4) segments [x1, y1, x2, y2]."""
    segs = cv2.HoughLinesP(binary, rho, np.deg2rad(theta_deg), int(threshold),
                           minLineLength=min_line_length, maxLineGap=max_line_gap)
    # OpenCV < 4.11 returns (N, 1, 4), newer versions (N, 4): reshape handles both.
    return np.zeros((0, 4), np.float32) if segs is None else segs.reshape(-1, 4).astype(np.float32)


def detect_line_segments(img_bgr: np.ndarray, mask: np.ndarray | None, cfg: dict, return_steps: bool = False):
    """Top-hat -> edge map -> Hough with parameters from configs/calibration.yaml -> m1.lines.

    cfg["hough_input"]: "canny" (default, as in the proposal) or "tophat_binary".
    cfg["enhance"]: "tophat" (default) or "none" (plain masked grayscale; ablation only).
    """
    if cfg.get("enhance", "tophat") == "tophat":
        th = white_tophat(img_bgr, mask, cfg["tophat_ksize"], cfg.get("mask_erode", 0))
    else:
        th = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if cfg.get("hough_input", "canny") == "canny":
        binary = canny_edges(th, cfg["canny_low"], cfg["canny_high"], cfg.get("blur_ksize", 3))
    else:
        binary = binarize(th, cfg.get("binary_thresh"))
    if mask is not None:
        # mask the *edge map* (masking the grey image first would create an artificial
        # edge along the mask border)
        m = mask
        if cfg.get("mask_erode", 0) > 0:
            k = cfg["mask_erode"]
            m = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        binary = np.where(m > 0, binary, 0).astype(np.uint8)
    segs = hough_segments(binary, cfg["hough_rho"], cfg["hough_theta_deg"], cfg["hough_threshold"],
                          cfg["min_line_length"], cfg["max_line_gap"])
    if return_steps:
        return segs, {"tophat": th, "binary": binary}
    return segs


def draw_segments(img: np.ndarray, segs: np.ndarray, color=(0, 0, 255), thickness: int = 2) -> np.ndarray:
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for x1, y1, x2, y2 in np.round(segs).astype(int):
        cv2.line(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    return out

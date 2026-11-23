"""M1 end to end on one image: pitch mask -> top-hat -> Canny -> Hough -> line matching -> H.

A convenience wrapper for scripts (evaluation, photo and video demos). The notebooks call
the individual steps one by one so that every intermediate result can be shown.
"""
from __future__ import annotations

import numpy as np

from . import classical_hough as ch
from . import pitch_mask as pm
from .line_matching import estimate_homography


def run_m1(img: np.ndarray, cfg: dict, template) -> dict:
    """img: BGR image of any size. cfg: the `m1` section of configs/calibration.yaml.

    Returns the dict of `estimate_homography` with `H` (accepted homography or None) and
    `H_best` (best hypothesis, accepted or not) rescaled to the full image (image px ->
    pitch m), plus the intermediates at processing resolution: `small` (resized image),
    `scale` (small = scale * full), `mask` (pitch mask) and `segments` (Hough segments)."""
    small, s = ch.resize_to_width(img, cfg["process_width"])
    mask = pm.pitch_mask(small, cfg["pitch_mask"])
    segs, steps = ch.detect_line_segments(small, mask, cfg["lines"], return_steps=True)
    res = estimate_homography(segs, steps["binary"], mask, cfg["matching"], template)
    S = np.diag([s, s, 1.0])                              # full resolution -> processing resolution
    for k in ("H", "H_best"):
        if res.get(k) is not None:
            res[k] = res[k] @ S
    res.update(small=small, scale=s, mask=mask, segments=segs)
    return res

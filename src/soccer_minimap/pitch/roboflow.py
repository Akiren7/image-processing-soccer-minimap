"""Mapping between the Roboflow `sports` 32-point soccer pitch layout and our keypoints.

Reference: roboflow/sports, sports/configs/soccer.py (SoccerPitchConfiguration).
Their pitch is 120 x 70 m with a 20.15 m deep / 41 m wide penalty area, i.e. NOT
IFAB dimensions, so the mapping is *semantic* (same painted feature), never by
coordinates. Both layouts share the orientation: x along the length, y along the
width, origin at a corner.

Roboflow vertices 11/12 and 19/20 are not real line intersections: they lie on the
penalty-area front line at the goal-area y. Our names for them are *_PA_FRONT_GA_*.

Assumption to verify on the actual Roboflow dataset before training on it:
keypoint index i in the YOLO-pose labels equals vertex i+1 of `vertices`.
"""
from __future__ import annotations

import numpy as np

# Roboflow vertex number (1-based) -> our keypoint name, in Roboflow order.
ROBOFLOW_32_TO_OURS: list[str] = [
    "L_CORNER_T",        # 1
    "L_PA_GOALLINE_T",   # 2
    "L_GA_GOALLINE_T",   # 3
    "L_GA_GOALLINE_B",   # 4
    "L_PA_GOALLINE_B",   # 5
    "L_CORNER_B",        # 6
    "L_GA_FRONT_T",      # 7
    "L_GA_FRONT_B",      # 8
    "L_PENALTY_SPOT",    # 9
    "L_PA_FRONT_T",      # 10
    "L_PA_FRONT_GA_T",   # 11
    "L_PA_FRONT_GA_B",   # 12
    "L_PA_FRONT_B",      # 13
    "C_HALFWAY_T",       # 14
    "C_CIRCLE_T",        # 15
    "C_CIRCLE_B",        # 16
    "C_HALFWAY_B",       # 17
    "R_PA_FRONT_T",      # 18
    "R_PA_FRONT_GA_T",   # 19
    "R_PA_FRONT_GA_B",   # 20
    "R_PA_FRONT_B",      # 21
    "R_PENALTY_SPOT",    # 22
    "R_GA_FRONT_T",      # 23
    "R_GA_FRONT_B",      # 24
    "R_CORNER_T",        # 25
    "R_PA_GOALLINE_T",   # 26
    "R_GA_GOALLINE_T",   # 27
    "R_GA_GOALLINE_B",   # 28
    "R_PA_GOALLINE_B",   # 29
    "R_CORNER_B",        # 30
    "C_CIRCLE_L",        # 31
    "C_CIRCLE_R",        # 32
]


def roboflow_vertices_m() -> np.ndarray:
    """The 32 Roboflow vertices in metres, using *their* (non-IFAB) dimensions.
    Only used to check that the semantic mapping preserves the layout."""
    w, l = 70.0, 120.0
    pbw, pbl, gbw, gbl, r, ps = 41.0, 20.15, 18.32, 5.5, 9.15, 11.0
    v = [
        (0, 0), (0, (w - pbw) / 2), (0, (w - gbw) / 2), (0, (w + gbw) / 2), (0, (w + pbw) / 2), (0, w),
        (gbl, (w - gbw) / 2), (gbl, (w + gbw) / 2), (ps, w / 2),
        (pbl, (w - pbw) / 2), (pbl, (w - gbw) / 2), (pbl, (w + gbw) / 2), (pbl, (w + pbw) / 2),
        (l / 2, 0), (l / 2, w / 2 - r), (l / 2, w / 2 + r), (l / 2, w),
        (l - pbl, (w - pbw) / 2), (l - pbl, (w - gbw) / 2), (l - pbl, (w + gbw) / 2), (l - pbl, (w + pbw) / 2),
        (l - ps, w / 2), (l - gbl, (w - gbw) / 2), (l - gbl, (w + gbw) / 2),
        (l, 0), (l, (w - pbw) / 2), (l, (w - gbw) / 2), (l, (w + gbw) / 2), (l, (w + pbw) / 2), (l, w),
        (l / 2 - r, w / 2), (l / 2 + r, w / 2),
    ]
    return np.array(v, dtype=float)


def roboflow_to_our_ids(template) -> list[int]:
    """Our keypoint id for each Roboflow keypoint index (0-based)."""
    return [template.keypoint_id(n) for n in ROBOFLOW_32_TO_OURS]

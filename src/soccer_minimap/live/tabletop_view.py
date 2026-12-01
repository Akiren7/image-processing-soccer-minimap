"""Tabletop demo: one-off calibration of the fixed camera and the rendered view (camera + minimap +
heatmap). Shared by scripts/tabletop_live.py (live camera / recorded video) and notebook 05.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..calibration.m1 import run_m1
from ..config import load_config
from ..geometry import apply_homography
from ..pitch import overlay_template_on_image
from ..projection.heatmap import render_heatmap

PAWN_BGR = {"red": (40, 40, 220), "blue": (220, 110, 30)}
BALL_BGR = (0, 140, 255)


def calibrate(frames, cfg, tpl, agree_m: float = 2.0, return_all: bool = False):
    """M1 on a few frames of the fixed camera. Returns the accepted result that most of the other
    frames agree with (ties: higher score), or None. The highest score alone is not enough: with a
    low camera a wrong hypothesis stretched along the viewing direction can win on a single frame
    (2nd A4 test, 28 Nov: one frame of five scored 71 with a wrong H, the others 65 with the right one).
    Agreement: median distance (pitch m) between the two homographies' projections of a 5 x 4 grid
    over the lower 2/3 of the image. return_all: also return every M1 result (for notebook 05)."""
    allres = [run_m1(f, cfg, tpl) for f in frames]
    res = [r for r in allres if r["H"] is not None]
    if not res:
        return (None, allres) if return_all else None
    h, w = frames[0].shape[:2]
    grid = np.array([[x, y] for x in np.linspace(0.1 * w, 0.9 * w, 5) for y in np.linspace(0.35 * h, 0.95 * h, 4)])
    proj = [apply_homography(r["H"], grid) for r in res]
    support = [sum(np.nanmedian(np.linalg.norm(p - q, axis=1)) < agree_m for q in proj) for p in proj]
    best = max(range(len(res)), key=lambda i: (support[i], res[i]["score"]))
    res[best]["support"] = f"{support[best]}/{len(frames)} frames agree"
    return (res[best], allres) if return_all else res[best]


def draw(frame, H, st, sess, renderer, tpl, team, fps_txt, trail, cache):
    """Camera image (projected pitch lines, accepted / rejected colour blobs) next to the minimap,
    the selected team's heatmap and a text panel (ball speed, distance per pawn)."""
    # the camera is fixed: the projected pitch lines are drawn once and reused
    if cache.get("lines_H") is not H:
        blank = np.zeros_like(frame)
        cache["lines"] = overlay_template_on_image(blank, H, tpl, color=(0, 0, 255), thickness=1).any(axis=2)
        cache["lines_H"] = H
    vis = frame.copy()
    vis[cache["lines"]] = (0, 0, 255)
    for colour, blobs in st.raw_blobs.items():          # rejected colour blobs: thin grey boxes
        for b in blobs:
            if not any(b is a for a in st.blobs.get(colour, [])):
                x0, y0, x1, y1 = b.bbox.astype(int)
                cv2.rectangle(vis, (x0, y0), (x1, y1), (150, 150, 150), 1)
    for colour, blobs in st.blobs.items():               # accepted (after size / ball filters)
        for b in blobs:
            x0, y0, x1, y1 = b.bbox.astype(int)
            cv2.rectangle(vis, (x0, y0), (x1, y1), PAWN_BGR.get(colour, BALL_BGR), 2)
            c = tuple(np.round(b.bottom if colour != "ball" else b.centroid).astype(int))
            cv2.circle(vis, c, 5, PAWN_BGR.get(colour, BALL_BGR), -1, cv2.LINE_AA)
    mini = renderer.draw_pitch()
    for (colour, pid), pos in st.pawns.items():
        c = tuple(np.round(renderer.to_px(pos)[0]).astype(int))
        cv2.circle(mini, c, 9, PAWN_BGR[colour], -1, cv2.LINE_AA)
        cv2.putText(mini, str(pid), (c[0] - 5, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    for a, b in zip(trail[:-1], trail[1:]):
        cv2.line(mini, *(tuple(np.round(renderer.to_px(x)[0]).astype(int)) for x in (a, b)), BALL_BGR, 2, cv2.LINE_AA)
    if st.ball is not None:
        cv2.circle(mini, tuple(np.round(renderer.to_px(st.ball)[0]).astype(int)), 7, BALL_BGR, -1, cv2.LINE_AA)
    cache["n"] = cache.get("n", 0) + 1
    if cache["n"] % 15 == 1 or cache.get("team") != team or "heat" not in cache:   # heatmap twice a second
        keys = [k for k in sess.heat if k[0] == team]
        total = sum(sess.heat[k].counts for k in keys) if keys else np.zeros((sess.grid.ny, sess.grid.nx))
        hs = cache.setdefault("style", load_config("pitch").get("heatmap", {}))
        sig = hs.get("sigma_cells", 1.0)
        cache["heat"] = render_heatmap(cv2.GaussianBlur(total, (0, 0), sig) if keys else total, renderer, hs)
        cache["team"] = team
    heat = cache["heat"]
    rw = 560
    rh = int(renderer.size[1] * rw / renderer.size[0])
    h = 2 * rh + 150                                   # minimap + heatmap + text lines
    left = cv2.resize(vis, (int(vis.shape[1] * h / vis.shape[0]), h))
    right = np.full((h, rw, 3), 25, np.uint8)
    right[:rh] = cv2.resize(mini, (rw, rh))
    right[rh + 30:2 * rh + 30] = cv2.resize(heat, (rw, rh))
    cv2.putText(right, f"{team} team heatmap (time)  [t: switch]", (8, rh + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (235, 235, 235), 1, cv2.LINE_AA)
    y = 2 * rh + 55
    speed = (f"{st.ball_speed * 3.6:.0f} km/h  (paper {st.ball_speed_paper:.0f} cm/s)"
             if st.ball_speed is not None else "-")
    lines = [f"ball speed (real-pitch scale): {speed}   {fps_txt}"]
    dists = [f"{c[0]}{pid}: {sess.distance((c, pid)):.0f} m" for (c, pid) in sorted(st.pawns)]
    lines += [", ".join(dists[i:i + 4]) for i in range(0, len(dists), 4)]
    for s in lines:
        cv2.putText(right, s, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        y += 22
    return np.hstack([left, right])

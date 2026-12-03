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


def heatmap_panels(sess, renderer, style: dict | None = None) -> dict:
    """Time-weighted heatmaps of the session: one per pawn colour (all ids of that colour) and one of
    the ball (frames where it was measured). Returns {"red": img, "blue": img, "ball": img}."""
    hs = style if style is not None else load_config("pitch").get("heatmap", {})
    sig = hs.get("sigma_cells", 1.0)
    out = {}
    for colour in sess.cfg["pawn_colors"]:
        keys = [k for k in sess.heat if k[0] == colour]
        total = sum(sess.heat[k].counts for k in keys) if keys else np.zeros((sess.grid.ny, sess.grid.nx))
        out[colour] = render_heatmap(cv2.GaussianBlur(total, (0, 0), sig) if keys else total, renderer, hs)
    b = sess.ball_heat.counts
    out["ball"] = render_heatmap(cv2.GaussianBlur(b, (0, 0), sig) if b.any() else b, renderer, hs)
    return out


def _tile(img, title, w, h, title_h=24):
    t = np.full((h + title_h, w, 3), 25, np.uint8)
    t[title_h:] = cv2.resize(img, (w, h))
    cv2.putText(t, title, (6, title_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    return t


def draw(frame, H, st, sess, renderer, tpl, fps_txt, trail, cache):
    """Camera image (projected pitch lines, accepted / rejected colour blobs) next to a 2 x 2 panel:
    minimap (pawns with ids; a hidden pawn is an outlined circle at its last position; ball and
    trail), ball heatmap, red and blue team heatmaps (time spent per 1 m cell), and a text line
    (ball speed, distance per pawn)."""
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
        hidden = (colour, pid) in st.hidden            # out of sight (hand): last position, outlined
        cv2.circle(mini, c, 9, PAWN_BGR[colour], 2 if hidden else -1, cv2.LINE_AA)
        cv2.putText(mini, str(pid), (c[0] - 5, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    PAWN_BGR[colour] if hidden else (255, 255, 255), 1, cv2.LINE_AA)
    for a, b in zip(trail[:-1], trail[1:]):
        cv2.line(mini, *(tuple(np.round(renderer.to_px(x)[0]).astype(int)) for x in (a, b)), BALL_BGR, 2, cv2.LINE_AA)
    if st.ball is not None:
        cv2.circle(mini, tuple(np.round(renderer.to_px(st.ball)[0]).astype(int)), 7, BALL_BGR, -1, cv2.LINE_AA)
    cache["n"] = cache.get("n", 0) + 1
    if cache["n"] % 15 == 1 or "heat" not in cache:                 # heatmaps about once a second
        hs = cache.setdefault("style", load_config("pitch").get("heatmap", {}))
        cache["heat"] = heatmap_panels(sess, renderer, hs)
    heat = cache["heat"]
    tw = 430
    th = int(renderer.size[1] * tw / renderer.size[0])
    ball_s = float(sess.ball_heat.counts.sum())
    colours = list(sess.cfg["pawn_colors"])[:2]
    top = np.hstack([_tile(mini, "minimap (outlined: pawn hidden, last position)", tw, th),
                     _tile(heat["ball"], f"ball heatmap (time; measured {ball_s:.0f} s)", tw, th)])
    bottom = np.hstack([_tile(heat[c], f"{c} team heatmap (time)", tw, th) for c in colours]
                       + [np.full((th + 24, tw, 3), 25, np.uint8)] * (2 - len(colours)))
    speed = (f"{st.ball_speed * 3.6:.0f} km/h  (paper {st.ball_speed_paper:.0f} cm/s)"
             if st.ball_speed is not None else "-")
    lines = [f"ball speed (real-pitch scale): {speed}   {fps_txt}"]
    dists = [f"{c[0]}{pid}: {sess.distance((c, pid)):.0f} m" for (c, pid) in sorted(st.pawns)]
    lines += [("distance: " if i == 0 else "          ") + ", ".join(dists[i:i + 4]) for i in range(0, len(dists), 4)]
    text = np.full((12 + 22 * len(lines), 2 * tw, 3), 25, np.uint8)
    for k, s in enumerate(lines):
        cv2.putText(text, s, (8, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
    right = np.vstack([top, bottom, text])
    h = max(right.shape[0], vis.shape[0])
    if right.shape[0] < h:
        right = np.vstack([right, np.full((h - right.shape[0], right.shape[1], 3), 25, np.uint8)])
    left = vis if vis.shape[0] == h else cv2.resize(vis, (int(vis.shape[1] * h / vis.shape[0]), h))
    return np.hstack([left, right])

"""Photo demo: M1 calibration (and optionally player detection) on one image -> minimap.

Shared by the command-line demo (scripts/demo_photo.py) and the browser app
(app/photo_demo_app.py). Two modes:
  broadcast - TV / SoccerNet frames: the camera filter expects a broadcast camera
              (configs/calibration.yaml, m1.matching.camera_prior)
  tabletop  - phone photo of the printed pitch: the camera filter expects a camera a few
              hundred pitch metres above the print on the ruler side (configs/tabletop.yaml)
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .calibration.m1 import run_m1
from .config import load_config, merge_config
from .geometry import apply_homography
from .pitch import MinimapRenderer, PitchTemplate, overlay_template_on_image

PANEL_W = 960
RED, BLUE, YELLOW, ORANGE, WHITE = (0, 0, 255), (255, 80, 0), (0, 230, 255), (0, 140, 255), (255, 255, 255)
MODES = ("broadcast", "tabletop")


def m1_config(mode: str = "broadcast", camera_prior: bool = True, min_score: float | None = None,
              hough_threshold: int | None = None) -> tuple[dict, str]:
    """M1 settings for a demo mode (+ optional overrides) and a one-line description."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    cfg = load_config("calibration")["m1"]
    text = "broadcast (camera filter: broadcast camera)"
    if mode == "tabletop":
        cfg = merge_config(cfg, load_config("tabletop").get("m1"))
        text = "tabletop (camera filter: phone above the print, ruler side)"
    if not camera_prior:
        cfg["matching"]["camera_prior"]["enabled"] = False
        text = mode + " (camera filter OFF)"
    if min_score is not None:
        cfg["matching"]["min_score"] = float(min_score)
    if hough_threshold is not None:
        cfg["lines"]["hough_threshold"] = int(hough_threshold)
    return cfg, text


def detect(detector, img: np.ndarray, mask_small: np.ndarray, dilate_px: int,
           person_conf: float | None = None, ball_conf: float | None = None):
    """Run the detector with separate score thresholds for people and the ball (YOLO itself
    has one threshold, so it runs with the lower one) and keep detections on the pitch."""
    from .detection.yolo_detector import filter_by_mask

    base = detector.kwargs["conf"]
    pc = base if person_conf is None else person_conf
    bc = base if ball_conf is None else ball_conf
    detector.kwargs["conf"] = min(pc, bc)
    try:
        dets = detector(img)
    finally:
        detector.kwargs["conf"] = base
    dets = [d for d in dets if d.score >= (bc if d.label == "ball" else pc)]
    mask_full = cv2.resize(mask_small, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    return filter_by_mask(dets, mask_full, dilate_px)


def gsr_check(frame, res: dict, tpl: PitchTemplate) -> dict:
    """Errors of M1's best homography against a SoccerNet-GSR annotated frame."""
    from .datasets.soccernet_gsr import PEOPLE_ROLES, gt_homography
    from .eval.calibration_metrics import grid_error, player_error

    H_ref, _, _ = gt_homography(frame, tpl)
    people = [o for o in frame.objects if o.role in PEOPLE_ROLES and o.pitch_xy is not None]
    return {"frame": frame, "people": people,
            "grid_err": grid_error(res["H_best"], H_ref, frame.width, frame.height),
            "player_err": player_error(res["H_best"], frame), "ref_err": player_error(H_ref, frame)}


def analyze(img: np.ndarray, cfg: dict, tpl: PitchTemplate, detector=None, det_cfg: dict | None = None,
            frame=None, person_conf: float | None = None, ball_conf: float | None = None) -> dict:
    """M1 (+ detection, + annotation check for a GSR frame). Returns res, dets, gsr, timing."""
    t0 = time.perf_counter()
    res = run_m1(img, cfg, tpl)
    timing = {"M1": time.perf_counter() - t0}
    dets = None
    if detector is not None:
        t0 = time.perf_counter()
        dets = detect(detector, img, res["mask"], det_cfg["filter"]["mask_dilate_px"], person_conf, ball_conf)
        timing["detection"] = time.perf_counter() - t0
    gsr = gsr_check(frame, res, tpl) if frame is not None else None
    return {"res": res, "dets": dets, "gsr": gsr, "timing": timing}


# ----------------------------------------------------------------------------- drawing

def put_text(img, text, org, scale=0.8, color=WHITE, thickness=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def to_width(img, width=PANEL_W):
    return cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)


def visible_area(renderer: MinimapRenderer, H: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Boolean minimap mask of the pitch area that the camera sees (minimap pixel -> pitch m
    -> image px, inside the image and in front of the camera)."""
    mw, mh = renderer.size
    xs, ys = np.meshgrid(np.arange(mw) + 0.5, np.arange(mh) + 0.5)
    pitch = np.c_[xs.ravel(), ys.ravel()] / renderer.scale - renderer.margin
    ref_pitch = apply_homography(H, np.array([img_w / 2, img_h - 1.0]))[0]
    px, ok = apply_homography(np.linalg.inv(H), pitch, return_valid=True, ref=ref_pitch)
    ok &= (px[:, 0] >= 0) & (px[:, 0] < img_w) & (px[:, 1] >= 0) & (px[:, 1] < img_h)
    return ok.reshape(mh, mw)


def project(H: np.ndarray, pts_px: np.ndarray, pad_m: float = 5.0) -> np.ndarray:
    """Image points -> pitch metres; points far outside the pitch become NaN."""
    if len(pts_px) == 0:
        return np.zeros((0, 2))
    p = apply_homography(H, np.asarray(pts_px, float).reshape(-1, 2))
    far = (p[:, 0] < -pad_m) | (p[:, 0] > 105 + pad_m) | (p[:, 1] < -pad_m) | (p[:, 1] > 68 + pad_m)
    p[far] = np.nan
    return p


def panel_lines(res: dict, label: bool = True) -> np.ndarray:
    """(1) pitch-mask outline (green) and Hough segments (red) at processing resolution."""
    p = res["small"].copy()
    contours, _ = cv2.findContours(res["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(p, contours, -1, (0, 255, 0), 2)
    for x1, y1, x2, y2 in np.round(res["segments"]).astype(int).reshape(-1, 4):
        cv2.line(p, (x1, y1), (x2, y2), RED, 2, cv2.LINE_AA)
    p = to_width(p)
    if label:
        put_text(p, f"1. pitch mask (green) + {len(res['segments'])} Hough segments (red)", (15, 35))
    return p


def panel_overlay(img: np.ndarray, res: dict, tpl: PitchTemplate, dets=None, gsr=None,
                  label: bool = True) -> np.ndarray:
    """(2) pitch model drawn with M1's homography (red: accepted, blue: rejected best guess)."""
    w = img.shape[1]
    H = res["H"]
    H_show = H if H is not None else res["H_best"]
    p = img.copy()
    if gsr is not None:
        for pts in gsr["frame"].lines.values():
            cv2.polylines(p, [np.round(pts).astype(np.int32)], False, YELLOW, 2, cv2.LINE_AA)
    if H_show is not None:
        p = overlay_template_on_image(p, H_show, tpl, color=RED if H is not None else BLUE,
                                      thickness=max(2, w // 640))
    for d in dets or []:
        x1, y1, x2, y2 = np.round(d.bbox).astype(int)
        cv2.rectangle(p, (x1, y1), (x2, y2), ORANGE if d.label == "ball" else YELLOW, max(2, w // 960))
    p = to_width(p)
    if label:
        head = ("2. pitch model with M1's homography (red)" if H is not None else
                "2. REJECTED - best guess (blue)" if H_show is not None else "2. no homography")
        put_text(p, head + ("  |  yellow lines: annotation" if gsr is not None else ""), (15, 35))
    return p


def panel_minimap(renderer: MinimapRenderer, res: dict, img_shape, dets=None, gsr=None,
                  label: bool = True) -> np.ndarray:
    """(3) minimap: area seen by the camera (shaded), projected players (yellow) and ball
    (orange); for a GSR frame also the annotated positions (white rings)."""
    h, w = img_shape[:2]
    H = res["H"]
    mm = renderer.draw_pitch()
    if H is not None:
        vis = visible_area(renderer, H, w, h) & ~(mm == renderer.line).all(-1)   # keep the lines white
        tint = np.zeros_like(mm)
        tint[:] = (0, 220, 255)
        mm[vis] = cv2.addWeighted(mm, 0.65, tint, 0.35, 0)[vis]
        if gsr is not None:          # annotated positions (rings) vs. annotated boxes projected with M1's H
            gt_pts = np.array([o.pitch_xy for o in gsr["people"]]).reshape(-1, 2)
            for c in np.round(renderer.to_px(gt_pts)).astype(int):
                cv2.circle(mm, tuple(c), 8, WHITE, 2, cv2.LINE_AA)
        if dets is not None:
            people = [d for d in dets if d.label != "ball"]
            balls = [d for d in dets if d.label == "ball"]
            mm = renderer.draw_points(mm, project(H, np.array([d.foot_px for d in people]).reshape(-1, 2)), YELLOW, 6)
            mm = renderer.draw_points(mm, project(H, np.array([d.foot_px for d in balls]).reshape(-1, 2)), ORANGE, 5)
        elif gsr is not None:
            feet = np.array([o.foot_px for o in gsr["people"]]).reshape(-1, 2)
            mm = renderer.draw_points(mm, project(H, feet), YELLOW, 6)
        if label:
            put_text(mm, "3. minimap: camera view (shaded)", (12, 28), 0.7)
    elif label:
        put_text(mm, "3. minimap: no accepted homography", (12, 28), 0.7)
    return to_width(mm)


def summary_lines(name: str, img_shape, out: dict, mode_text: str) -> list[str]:
    res, dets, gsr, timing = out["res"], out["dets"], out["gsr"], out["timing"]
    h, w = img_shape[:2]
    lines = [f"image: {name}  ({w} x {h})",
             f"mode: {mode_text}",
             f"M1 status: {res['status']}" + (f"  ({res['kind']})" if res.get("kind") else ""),
             f"score: {res['score']:.0f}   (accepted if >= min_score)",
             f"line candidates: {len(res['lines'])}   hypotheses: {res['n_hypotheses']}"
             f"   plausible camera: {res['n_plausible']}"]
    if timing:
        lines.append("time: " + "   ".join(f"{k} {v:.2f} s" for k, v in timing.items()))
    if dets is not None:
        n_people = sum(d.label != "ball" for d in dets)
        lines.append(f"detections on the pitch: {n_people} people, {len(dets) - n_people} ball")
    if gsr is not None:
        def m(v, missing):
            return f"{v:.2f} m" if np.isfinite(v) else f"n/a ({missing})"
        lines += ["SoccerNet-GSR annotation check:",
                  f"  grid error vs annotated lines: {m(gsr['grid_err'], 'too few annotated lines')}",
                  f"  player error (annotated boxes): {m(gsr['player_err'], 'no annotated positions')}",
                  f"  annotation noise (reference H): {m(gsr['ref_err'], 'no annotated positions')}"]
    return lines


def make_figure(name: str, img: np.ndarray, out: dict, mode_text: str, renderer: MinimapRenderer,
                tpl: PitchTemplate) -> np.ndarray:
    """The 2 x 2 demo figure: (1) mask + segments, (2) overlay, (3) minimap, (4) summary."""
    res, dets, gsr = out["res"], out["dets"], out["gsr"]
    p1 = panel_lines(res)
    p2 = panel_overlay(img, res, tpl, dets, gsr)
    mm = panel_minimap(renderer, res, img.shape, dets, gsr)
    info = np.full_like(mm, 30)
    lines = summary_lines(name, img.shape, out, mode_text)
    lines += ["", "minimap: yellow = projected players, orange = ball"]
    if gsr is not None:
        lines.append("         white rings = annotated positions")
    for i, t in enumerate(lines):
        put_text(info, t, (20, 45 + i * 38), 0.75)
    put_text(info, "4. summary", (20, info.shape[0] - 20), 0.7)
    top = np.hstack([p1, p2]) if p1.shape[0] == p2.shape[0] else np.hstack([p1, cv2.resize(p2, p1.shape[1::-1])])
    return np.vstack([top, np.hstack([mm, info])])

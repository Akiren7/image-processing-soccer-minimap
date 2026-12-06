"""Video pipeline for any video file (no annotations needed): web app Video tab, scripts/process_video.py.

The same steps as the SoccerNet-GSR pipeline (scripts/process_clip.py + scripts/analyze_clip.py),
without the comparisons against ground truth:

1. **Frames.** ffmpeg decodes the chosen part of the video, resampled to `fps` and scaled to
   `width` (imageio-ffmpeg; also works on paths that OpenCV cannot open on Windows).
2. **Per frame.** M1 homography on every `calib_every`-th frame (the camera moves slowly, the
   smoothing fills the frames in between), pitch mask on every frame, YOLO detection (people
   and ball) restricted to the pitch, shirt-colour feature of every person box.
3. **H2 smoothing** (calibration/smoothing.py, alpha-beta on 4 image points), **ByteTrack**
   (tracking/players.py), **T1 teams** (shirt colour + k-means, k = 2; frame label first, track
   majority when a frame has none), **ball** image track + flight correction (tracking/ball.py),
   foot points -> pitch. Optional (off by default): ball detections whose ground projection lies
   more than a margin outside the lines are dropped before the ball is tracked. Some broadcasts
   show spare balls lying by the advertising boards; the track jumped between them and the match
   ball, and the flight correction drew those jumps as flights across the pitch.
4. **Render.** Frame with the projected pitch model | live minimap; team A / team B / ball
   heatmaps (cumulative, coverage-normalised for the teams); 4 s closing screen with the final
   heatmaps. H.264, so it plays in browsers and on phones.

Frame-based settings that were chosen at 25 fps (smoothing hold, ball track gaps, flight padding)
are rescaled to the processing fps.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import cv2
import numpy as np

from .calibration import classical_hough as ch
from .calibration import pitch_mask as pm
from .calibration.m1 import run_m1
from .calibration.smoothing import smooth_sequence
from .geometry import apply_homography
from .photo_demo import detect
from .pitch import MinimapRenderer, PitchTemplate, overlay_template_on_image
from .projection.heatmap import HeatmapAccumulator, PitchGrid, render_heatmap
from .teams.hsv_kmeans import colour_feature, fit_teams, shirt_crop, track_majority
from .tracking.ball import ground_and_air, track_ball_image
from .tracking.players import PlayerTracker
from .videoio import H264Writer

LABELS = ("person", "player", "goalkeeper", "referee", "ball")
PERSON_IDS = (0, 1, 2, 3)
BALL_ID = 4
TEAM_BGR = {0: (60, 60, 230), 1: (230, 120, 40), None: (230, 230, 230)}   # team A red, team B blue, unknown
REF_FPS = 25.0            # frame rate the frame-based settings were chosen at (SoccerNet-GSR)


def default_config() -> dict:
    """The config sections analyse_video needs, from configs/*.yaml."""
    from .config import load_config

    cal = load_config("calibration")
    return {"m1": cal["m1"], "smoothing": cal["smoothing"], "detection": load_config("detection"),
            "teams": load_config("teams"), "tracking": load_config("tracking")}


def heatmap_style() -> dict:
    from .config import load_config

    return load_config("pitch").get("heatmap", {"sigma_cells": 1.0})


def make_detector(det_cfg: dict, finetuned: bool = True):
    """(YoloDetector, weights file name). finetuned: detection.yaml -> finetuned (SoccerNet-GSR
    weights, fetched from Drive on first use) instead of the COCO model."""
    from .detection.yolo_detector import YoloDetector

    cfg = copy.deepcopy(det_cfg)
    if finetuned and cfg.get("finetuned"):
        cfg["detector"].update(cfg["finetuned"])
    return YoloDetector.from_config(cfg), Path(cfg["detector"]["weights"]).name


# ----------------------------------------------------------------------------- reading
def probe(path) -> dict:
    """fps, size (w, h) and duration (s) of a video."""
    import imageio_ffmpeg

    gen = imageio_ffmpeg.read_frames(str(path))
    meta = next(gen)
    gen.close()
    return {"fps": float(meta.get("fps") or 25.0), "size": tuple(meta["size"]),
            "duration": float(meta.get("duration") or 0.0)}


def read_frames(path, fps: float, width: int = 1280, start_s: float = 0.0, max_s: float | None = None):
    """Yields BGR frames of [start_s, start_s + max_s) resampled to `fps` and scaled to `width`."""
    import imageio_ffmpeg

    out = ["-vf", f"fps={fps},scale={width}:-2"]
    if max_s:
        out += ["-t", f"{max_s:.3f}"]
    gen = imageio_ffmpeg.read_frames(str(path), input_params=["-ss", f"{start_s:.3f}"] if start_s > 0 else None,
                                     output_params=out)
    meta = next(gen)
    w, h = meta["size"]
    try:
        for raw in gen:
            yield cv2.cvtColor(np.frombuffer(raw, np.uint8).reshape(h, w, 3), cv2.COLOR_RGB2BGR)
    finally:
        gen.close()


# ----------------------------------------------------------------------------- distance
def path_length(pts: np.ndarray, fps: float, window: int = 25, step: int = 12, vmax: float = 10.0) -> float:
    """Distance covered (m) along a track of foot positions. The foot point jitters from frame to
    frame (box bottom, calibration); summed frame by frame that noise alone would add metres.
    So the path is smoothed with a centred moving average over `window` frames (edges handled by
    averaging over the frames that exist, nothing is cut off), sampled every `step` frames, and
    each step is capped at sprint speed `vmax`."""
    pts = np.asarray(pts, float)
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 3:
        return float("nan")
    k = np.ones(min(window, len(pts)))
    norm = np.convolve(np.ones(len(pts)), k, mode="same")
    sm = np.column_stack([np.convolve(pts[:, i], k, mode="same") / norm for i in (0, 1)])
    idx = np.unique(np.r_[np.arange(0, len(sm), step), len(sm) - 1])
    d = np.linalg.norm(np.diff(sm[idx], axis=0), axis=1)
    return float(np.minimum(d, vmax * np.diff(idx) / fps).sum())



def off_pitch_balls(pts_img: np.ndarray, H: np.ndarray | None, img_size: tuple[int, int], margin_m: float) -> np.ndarray:
    """(N,) bool: ball detections (bottom-centre image points) whose ground projection lies more
    than `margin_m` outside the pitch lines, or beyond the horizon (spare balls by the boards,
    the crowd). A ball in the air is projected beyond its true position, so a high ball near the
    lines is dropped too (the track bridges short gaps; on SNGS-087, 24 % of the real balls lie
    more than 1 m outside, hence the filter is optional). Without a homography nothing is dropped."""
    pts_img = np.asarray(pts_img, float).reshape(-1, 2)
    if H is None or not len(pts_img):
        return np.zeros(len(pts_img), bool)
    W, Hh = img_size
    g = apply_homography(H, pts_img, ref=(W / 2, Hh - 1))
    inside = (np.isfinite(g).all(1) & (g[:, 0] >= -margin_m) & (g[:, 0] <= 105.0 + margin_m)
              & (g[:, 1] >= -margin_m) & (g[:, 1] <= 68.0 + margin_m))
    return ~inside


def track_ball(F, H_use, people, fps: float, size: tuple[int, int], trk: dict, margin_m: float | None):
    """Ball image track + flight correction from the per-frame detection arrays F (x1 y1 x2 y2 score
    label_id). Ball detections more than margin_m outside the lines are dropped first (None = keep
    all). Returns (track, number of ball detections, number dropped)."""
    W, Hh = size
    det_balls = []
    for dets in F:
        b = dets[dets[:, 5] == BALL_ID]
        det_balls.append(np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3], b[:, 4]]) if len(b) else np.zeros((0, 3)))
    n_dets, n_off = sum(len(b) for b in det_balls), 0
    if margin_m is not None:
        for t, b in enumerate(det_balls):
            off = off_pitch_balls(b[:, :2], H_use[t], (W, Hh), margin_m)
            n_off += int(off.sum())
            det_balls[t] = b[~off]
    scale_px = W / 1920.0                                      # gate chosen on 1920-wide frames at 25 fps
    tr = track_ball_image(det_balls, init_conf=trk["init_conf"], gate_px=trk["gate_px"] * scale_px * REF_FPS / fps,
                          max_gap=_frames(trk["max_gap"], fps), kalman_q=trk["kalman_q"], kalman_r=trk["kalman_r"],
                          strong_conf=trk["strong_conf"])
    players_pitch = [p["pitch"][np.isfinite(p["pitch"]).all(1)] for p in people]
    ground_and_air(tr, H_use, players_pitch, fps, (W, Hh), air_speed_mps=trk["air_speed_mps"],
                   speed_half_window=_frames(trk["speed_half_window"], fps), touch_radius_m=trk["touch_radius_m"],
                   pad_frames=_frames(trk["pad_frames"], fps), merge_gap_frames=_frames(trk["merge_gap_frames"], fps))
    return tr, n_dets, n_off


def _frames(n_ref: int, fps: float, minimum: int = 1) -> int:
    """A frame count chosen at 25 fps, converted to `fps`."""
    return max(minimum, int(round(n_ref * fps / REF_FPS)))


# ----------------------------------------------------------------------------- analysis
def analyse_video(path, detector, cfg: dict, fps: float = 10.0, width: int = 1280, start_s: float = 0.0,
                  max_s: float | None = 20.0, calib_every: int = 3, person_conf: float = 0.25,
                  ball_conf: float = 0.10, weights_name: str = "", drop_off_pitch_ball: bool = False,
                  progress=None) -> dict:
    """cfg: {"m1", "smoothing", "detection", "teams", "tracking"} config sections.
    drop_off_pitch_ball: drop ball detections projected more than tracking.yaml ->
    ball.off_pitch_margin_m outside the lines (see off_pitch_balls).
    progress(fraction, text) is called while frames are processed."""
    m1_cfg, det_cfg, teams_cfg = cfg["m1"], cfg["detection"], cfg["teams"]
    c1 = teams_cfg["t1"]
    tpl = PitchTemplate()
    width = min(width, probe(path)["size"][0])                # never upscale a small video
    total = None
    if max_s:
        total = int(max_s * fps)
    H_m1, F, feats, owners = [], [], [], []
    size = None
    t_start = time.time()
    ms_m1, ms_det = [], []
    for t, img in enumerate(read_frames(path, fps, width, start_s, max_s)):
        size = (img.shape[1], img.shape[0])
        t0 = time.time()
        if t % calib_every == 0:
            res = run_m1(img, m1_cfg, tpl)
            H_m1.append(res["H"])
            mask = res["mask"]
            ms_m1.append(1000 * (time.time() - t0))
        else:
            H_m1.append(None)
            mask = pm.pitch_mask(ch.resize_to_width(img, m1_cfg["process_width"])[0], m1_cfg["pitch_mask"])
        t1 = time.time()
        dets = detect(detector, img, mask, det_cfg["filter"]["mask_dilate_px"], person_conf, ball_conf)
        ms_det.append(1000 * (time.time() - t1))
        arr = np.array([[*d.bbox, d.score, LABELS.index(d.label)] for d in dets], float).reshape(-1, 6)
        F.append(arr)
        for j, b in enumerate(arr):
            if int(b[5]) not in PERSON_IDS or b[3] - b[1] < c1["min_box_h"]:
                continue
            crop = shirt_crop(img, b[:4], c1["shirt_y"], c1["shirt_x"])
            f = colour_feature(crop, c1["grass_low"], c1["grass_high"], c1["h_bins"], c1["s_bins"]) if crop is not None else None
            if f is not None:
                feats.append(f)
                owners.append((t, j))
        if progress is not None:
            done = t + 1
            spf = (time.time() - t_start) / done
            frac = done / total if total else 0.0
            progress(min(frac, 0.99), f"frame {done}{'/' + str(total) if total else ''} ({spf:.2f} s/frame)")
    if not F:
        raise ValueError("no frames could be read from the video (check the start time and the file)")
    T, (W, Hh) = len(F), size

    # H2 smoothing (alpha-beta), with the hold time converted to this frame rate
    sm_cfg = dict(cfg["smoothing"])
    if "max_hold" in sm_cfg:
        sm_cfg["max_hold"] = _frames(sm_cfg["max_hold"], fps)
    H_use, _ = smooth_sequence(H_m1, (W, Hh), "ema", calib_every, **sm_cfg)

    # people: ByteTrack + foot points on the pitch
    tracker = PlayerTracker(fps, **teams_cfg["tracker"])
    people = []
    for t, dets in enumerate(F):
        sel = np.isin(dets[:, 5], PERSON_IDS)
        p = dets[sel]
        ids = tracker.update(p[:, :4], p[:, 4]) if len(p) else np.zeros(0, int)
        feet = np.column_stack([(p[:, 0] + p[:, 2]) / 2, p[:, 3]]) if len(p) else np.zeros((0, 2))
        pitch = (apply_homography(H_use[t], feet, ref=(W / 2, Hh - 1)) if (H_use[t] is not None and len(p))
                 else np.full((len(p), 2), np.nan))
        people.append({"boxes": p[:, :4], "conf": p[:, 4], "ids": ids, "pitch": pitch, "cls": p[:, 5].astype(int),
                       "row": np.flatnonzero(sel)})

    # T1 teams: k-means on the shirt features of every fit_every-th frame (all frames if too few)
    for p in people:
        p["team_frame"] = [None] * len(p["boxes"])
    if len(feats) >= 4:
        feats = np.array(feats)
        fit_idx = [i for i, (t, _) in enumerate(owners) if t % c1["fit_every"] == 0]
        km = fit_teams(feats[fit_idx] if len(fit_idx) >= 10 else feats)
        row_to_j = [{r: j for j, r in enumerate(p["row"])} for p in people]
        for (t, r), lab in zip(owners, km.predict(feats)):
            people[t]["team_frame"][row_to_j[t][r]] = int(lab)
    maj = track_majority([i for p in people for i in p["ids"]], [l for p in people for l in p["team_frame"]])
    for p in people:
        p["team"] = [l if l is not None else maj.get(i) for i, l in zip(p["ids"], p["team_frame"])]

    # ball: image track -> pitch, flight segments corrected (frame-based settings rescaled)
    trk = dict(cfg["tracking"]["ball"])
    trk.update((trk.get("by_detector") or {}).get(weights_name, {}))
    margin = trk.get("off_pitch_margin_m") if drop_off_pitch_ball else None
    tr, n_ball_dets, n_off_pitch = track_ball(F, H_use, people, fps, (W, Hh), trk, margin)

    # distance per track seen for at least 5 s
    dk = cfg["tracking"].get("distance", {"window_frames": 25, "step_frames": 12, "vmax_mps": 10})
    ids, counts = np.unique([i for p in people for i in p["ids"] if i >= 0], return_counts=True)
    tracks = []
    for tid, cnt in zip(ids, counts):
        pts, teams = [], []
        for p in people:
            j = np.flatnonzero(p["ids"] == tid)
            if len(j):
                pts.append(p["pitch"][j[0]])
                teams.append(p["team"][j[0]])
        known = [x for x in teams if x is not None]
        team = max(set(known), key=known.count) if known else None
        d = (path_length(np.array(pts), fps, _frames(dk["window_frames"], fps, 2), _frames(dk["step_frames"], fps),
                         dk["vmax_mps"]) if cnt >= 5 * fps else np.nan)
        tracks.append({"track": int(tid), "team": team, "observed_s": cnt / fps, "distance_m": d})
    return {"fps": fps, "size": (W, Hh), "width": width, "start_s": start_s, "frames": T, "H_m1": H_m1, "H": H_use,
            "people": people, "ball": tr, "tracks": tracks, "calib_every": calib_every,
            "ball_detections": n_ball_dets, "ball_dropped_off_pitch": n_off_pitch, "off_pitch_margin_m": margin,
            "ms_m1": float(np.mean(ms_m1)) if ms_m1 else np.nan, "ms_det": float(np.mean(ms_det)),
            "s_per_frame": (time.time() - t_start) / T}


def summary(res: dict) -> dict:
    T = res["frames"]
    calibrated = [h for t, h in enumerate(res["H_m1"]) if t % res["calib_every"] == 0]
    return {"frames": T, "seconds": T / res["fps"],
            "m1_accepted": float(np.mean([h is not None for h in calibrated])) if calibrated else 0.0,
            "with_homography": float(np.mean([h is not None for h in res["H"]])),
            "players_per_frame": float(np.mean([np.isfinite(p["pitch"]).all(1).sum() for p in res["people"]])),
            "ball_frames": float(np.mean(np.isfinite(res["ball"].ground_xy).all(1))),
            "flight_frames": float(np.mean(res["ball"].in_air)),
            "s_per_frame": res["s_per_frame"]}


# ----------------------------------------------------------------------------- rendering
def _fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Scale into w x h keeping the aspect ratio (letterbox): phone videos may be portrait."""
    s = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, (max(1, int(round(img.shape[1] * s))), max(1, int(round(img.shape[0] * s)))),
                       interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), 25, np.uint8)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def _side(side_of: dict, k: int) -> str:
    """", left" when the team's attacking side is known (SoccerNet-GSR labels), else nothing."""
    return f", {side_of[k]}" if k in side_of else ""


def final_heatmaps(name, renderer, team_acc, ball_acc, side_of, fps, size, seconds, hs):
    """Closing screen: where each team, all players and the ball spent the most time in the clip."""
    W, Hh = size
    pw = 760                                                  # 2 x 2 panels fit the 1920 x 1178 frame
    ph = int(round(pw * renderer.size[1] / renderer.size[0]))
    canvas = np.full((Hh, W, 3), 25, np.uint8)
    both = HeatmapAccumulator(team_acc[0].grid)
    both.counts = team_acc[0].counts + team_acc[1].counts
    both.coverage = team_acc[0].coverage                     # same frames in view for both teams
    panels = [(team_acc[0].density(hs["sigma_cells"]), f"team A (red{_side(side_of, 0)})"),
              (team_acc[1].density(hs["sigma_cells"]), f"team B (blue{_side(side_of, 1)})"),
              (both.density(hs["sigma_cells"]), "all players"),
              (ball_acc.time_map(fps, hs["sigma_cells"]), "ball")]
    cv2.putText(canvas, f"{name}: final heatmaps of the clip ({seconds:.0f} s) - where the most time was spent",
                (40, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2, cv2.LINE_AA)
    x_off, y_off, label_h = (W - 2 * pw) // 3, 52, 26
    for i, (vals, title) in enumerate(panels):
        r, c = divmod(i, 2)
        x = x_off + c * (pw + x_off)
        y = y_off + r * (ph + label_h + 8)
        cv2.putText(canvas, title, (x, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 235), 1, cv2.LINE_AA)
        img = cv2.resize(render_heatmap(vals, renderer, hs), (pw, ph), interpolation=cv2.INTER_AREA)
        canvas[y + label_h:y + label_h + ph, x:x + pw] = img[: max(0, min(ph, Hh - y - label_h))]
    cv2.putText(canvas, "players: average number in a cell while it was in view (grey: never in view) | ball: time per cell",
                (40, Hh - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    return canvas


def render_video(out_path, frames, H_use, people, tr, renderer: MinimapRenderer, grid: PitchGrid, side_of: dict,
                 fps: float, size, title: str, hs: dict, frame_numbers=None, max_frames=None, progress=None):
    """Layout (1920 wide): frame with the projected pitch model | live minimap + status
                           team A heatmap | team B heatmap | ball heatmap (all cumulative),
    then 4 s of final heatmaps. `frames` yields the BGR frames (size = original frame size).
    Returns the closing-screen image."""
    W, Hh = size
    tpl = renderer.template
    base = renderer.draw_pitch()
    pw = 640
    ph = int(round(base.shape[0] * pw / base.shape[1]))
    top_h, label_h = 720, 28
    canvas_h = top_h + label_h + ph
    vw = H264Writer(out_path, fps, (1920, canvas_h))      # H.264: plays on phones / WhatsApp / PowerPoint
    acc = {0: HeatmapAccumulator(grid), 1: HeatmapAccumulator(grid)}
    ball_acc = HeatmapAccumulator(grid)
    n = len(people) if max_frames is None else min(max_frames, len(people))
    trail = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    p0, p1 = renderer.to_px(np.array([[0.0, 0.0], [105.0, 68.0]]))
    shade_size = (int(round(p1[0] - p0[0])), int(round(p1[1] - p0[1])))
    x0, y0 = np.round(p0).astype(int)

    def text(img, s, org, scale=0.6, color=(235, 235, 235)):
        cv2.putText(img, s, org, font, scale, color, 1, cv2.LINE_AA)

    for t, img in enumerate(frames):
        if t >= n:
            break
        H = H_use[t]
        if H is not None:
            img = overlay_template_on_image(img, H, tpl, color=(0, 0, 255), thickness=2, ref_px=(W / 2, Hh - 1))
        p = people[t]
        for b, tm in zip(p["boxes"], p["team"]):
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), TEAM_BGR.get(tm, TEAM_BGR[None]), 2)
        if np.isfinite(tr.xy_img[t]).all():
            cv2.circle(img, tuple(np.round(tr.xy_img[t] - [0, 6]).astype(int)), 12, (0, 140, 255), 3)
        left = _fit(img, 1280, top_h)

        mini = base.copy()
        if H is not None:
            vis = grid.visible(H, (W, Hh))
            for k in (0, 1):
                sel = np.array([tm == k for tm in p["team"]], bool)
                acc[k].add(p["pitch"][sel] if sel.any() else np.zeros((0, 2)), visible=vis)
            shade = cv2.resize(vis.astype(np.uint8), shade_size, interpolation=cv2.INTER_NEAREST)
            roi = mini[y0:y0 + shade.shape[0], x0:x0 + shade.shape[1]]
            roi[shade > 0] = (0.75 * roi[shade > 0] + 0.25 * np.array([200, 230, 230])).astype(np.uint8)
        for pt, tm in zip(p["pitch"], p["team"]):
            if np.isfinite(pt).all():
                c = tuple(np.round(renderer.to_px(pt)[0]).astype(int))
                cv2.circle(mini, c, 7, TEAM_BGR.get(tm, TEAM_BGR[None]), -1, cv2.LINE_AA)
                cv2.circle(mini, c, 7, (20, 20, 20), 1, cv2.LINE_AA)
        if np.isfinite(tr.ground_xy[t]).all():
            trail.append((tr.ground_xy[t], bool(tr.in_air[t])))
            ball_acc.add(tr.ground_xy[t][None], weight=REF_FPS / fps)   # time-weighted like 25 fps frames
        trail = trail[-int(2 * fps):]
        for (a, fa), (b, fb) in zip(trail[:-1], trail[1:]):
            if np.linalg.norm(a - b) > 15:          # do not draw jumps (lost track, camera cut)
                continue
            pa, pb = (tuple(np.round(renderer.to_px(x)[0]).astype(int)) for x in (a, b))
            cv2.line(mini, pa, pb, (0, 230, 255) if (fa or fb) else (0, 140, 255), 2, cv2.LINE_AA)
        if trail:
            cv2.circle(mini, tuple(np.round(renderer.to_px(trail[-1][0])[0]).astype(int)), 6, (0, 140, 255), -1, cv2.LINE_AA)

        canvas = np.full((canvas_h, 1920, 3), 25, np.uint8)
        canvas[:top_h, :1280] = left
        canvas[:ph, 1280:] = cv2.resize(mini, (pw, ph), interpolation=cv2.INTER_AREA)
        y = ph + 34
        status = "homography ok" if H is not None else "no homography"
        ball_state = ("-" if not np.isfinite(tr.ground_xy[t]).all()
                      else ("in the air (shadow interpolated)" if tr.in_air[t] else "on the ground"))
        head = f"{title}  frame {frame_numbers[t]}  ({t / fps:5.1f} s)" if frame_numbers else f"{title}  ({t / fps:5.1f} s)"
        for s in (head, f"calibration: M1 + smoothing, {status}",
                  f"players on the minimap: {int(np.isfinite(p['pitch']).all(1).sum())}", f"ball: {ball_state}",
                  "red / blue: teams (T1, shirt colour + k-means)", "orange: ball, yellow trail: flight",
                  "shaded: part of the pitch in view"):
            text(canvas, s, (1295, y))
            y += 30
        heat = [render_heatmap(acc[0].density(hs["sigma_cells"]), renderer, hs),
                render_heatmap(acc[1].density(hs["sigma_cells"]), renderer, hs),
                render_heatmap(ball_acc.time_map(REF_FPS, hs["sigma_cells"]), renderer, hs)]
        names = [f"team A (red{_side(side_of, 0)}) - players per cell while in view",
                 f"team B (blue{_side(side_of, 1)}) - players per cell while in view", "ball - time per cell"]
        for k, (hm, nm) in enumerate(zip(heat, names)):
            canvas[top_h + label_h:, 640 * k:640 * (k + 1)] = cv2.resize(hm, (pw, ph), interpolation=cv2.INTER_AREA)
            text(canvas, nm, (640 * k + 8, top_h + 20), 0.55)
        vw.write(canvas)
        if progress is not None and (t % 10 == 0 or t + 1 == n):
            progress((t + 1) / n, f"rendering {t + 1}/{n}")
    # closing screen: the final heatmaps of the whole clip, held for a few seconds
    final = final_heatmaps(title, renderer, acc, ball_acc, side_of, REF_FPS, (1920, canvas_h), n / fps, hs)
    for _ in range(int(4 * fps)):
        vw.write(final)
    vw.close()
    return final


def process_video(path, out_path, detector, cfg: dict, renderer: MinimapRenderer, hs: dict, title: str | None = None,
                  progress=None, **kw) -> dict:
    """analyse_video + render_video; progress(fraction, text) over both stages (analysis ~85 %)."""
    path = Path(path)
    title = title or path.stem
    an = (lambda f, s: progress(0.85 * f, s)) if progress else None
    res = analyse_video(path, detector, cfg, progress=an, **kw)
    rp = (lambda f, s: progress(0.85 + 0.15 * f, s)) if progress else None
    frames = read_frames(path, res["fps"], res["width"], res["start_s"], kw.get("max_s", 20.0))
    res["final"] = render_video(out_path, frames, res["H"], res["people"], res["ball"], renderer, PitchGrid(1.0),
                                {}, res["fps"], res["size"], title, hs, progress=rp)
    res["video"] = Path(out_path)
    return res

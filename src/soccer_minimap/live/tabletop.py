"""Tabletop demo: per-frame processing for a fixed phone camera above the printed pitch.

The camera does not move, so M1 runs once (calibration) and every frame only needs colour
segmentation, which is fast enough for a live webcam:

1. **Colour segmentation.** HSV thresholds (cv2.inRange; red wraps around hue 0, so it has two
   ranges) for the red and blue pawns and the orange ball, restricted to the printed pitch
   (+ a margin), cleaned with a morphological opening, split into connected components
   (cv2.connectedComponentsWithStats) and filtered by area.
2. **Ground point.** A pawn stands on the paper: its ground point is the bottom of its blob
   (like the bottom-centre of a player's box). The ball's blob centre is the ball's centre,
   one radius above the paper; with the camera position known from the homography (Zhang,
   calibration/homography.py) the projection is corrected exactly:
       ground = C_xy + (p - C_xy) * (h - r) / h      (camera height h, ball radius r).
3. **Identities.** Pawns of one colour are matched frame to frame by pitch distance (Hungarian
   assignment); a pawn missing for a few frames (hand in the way) keeps its id and position.
4. **Heatmaps and distance.** Each pawn's heatmap accumulates time (dt-weighted, so a slow frame
   does not distort it); distance is the length of its smoothed path.
5. **Ball speed.** A constant-velocity Kalman filter on the ball's pitch position (metres, with
   real time steps) gives the speed in real-pitch m/s (the print is a scaled copy of the pitch).
Settings: configs/tabletop.yaml -> live.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..calibration.homography import camera_from_homographies
from ..geometry import apply_homography
from ..projection.heatmap import HeatmapAccumulator, PitchGrid


@dataclass
class Blob:
    label: str
    centroid: np.ndarray       # image px
    bottom: np.ndarray         # image px, lowest point of the blob (centre column)
    area: float


def colour_mask(hsv: np.ndarray, ranges) -> np.ndarray:
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return m


def find_blobs(img: np.ndarray, colors: dict, region: np.ndarray | None = None, open_ksize: int = 3) -> dict:
    """colors: {label: {"ranges": [[lo, hi], ...], "min_area": a, "max_area": b}} (areas in px).
    Returns {label: [Blob, ...]} sorted by area (largest first)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
    out = {}
    for label, c in colors.items():
        m = colour_mask(hsv, c["ranges"])
        if region is not None:
            m &= region
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        blobs = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if not c["min_area"] <= area <= c["max_area"]:
                continue
            x, y, w, h = stats[i, :4]
            cx = cents[i][0]
            blobs.append(Blob(label, np.array(cents[i], float), np.array([cx, y + h - 1.0]), float(area)))
        out[label] = sorted(blobs, key=lambda b: -b.area)
    return out


def pitch_region(H: np.ndarray, img_size: tuple[int, int], margin_m: float = 6.0, step: int = 4) -> np.ndarray:
    """Image mask of the printed pitch plus a margin: pixels (on a `step` grid) whose pitch position
    lies in the enlarged rectangle. Done image -> pitch rather than by filling the projected
    corners: with a low camera the far corners plus the margin lie beyond the horizon, their
    projection flips sign and the filled polygon came out empty (2nd A4 test, 28 Nov)."""
    W, Hh = img_size
    ys, xs = np.mgrid[step / 2:Hh:step, step / 2:W:step]
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    ref = apply_homography(np.linalg.inv(H), np.array([[52.5, 34.0]]))[0]   # image of the centre spot
    p = apply_homography(H, pts, ref=ref if np.isfinite(ref).all() else None)
    with np.errstate(invalid="ignore"):
        ok = ((p[:, 0] >= -margin_m) & (p[:, 0] <= 105.0 + margin_m)
              & (p[:, 1] >= -margin_m) & (p[:, 1] <= 68.0 + margin_m))
    small = ok.reshape(xs.shape).astype(np.uint8) * 255
    return cv2.resize(small, (W, Hh), interpolation=cv2.INTER_NEAREST)


def camera_on_pitch(H: np.ndarray, img_size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Camera position above the pitch implied by H: (C_xy in pitch m, height in pitch m)."""
    W, Hh = img_size
    ref = np.append(apply_homography(H, np.array([[W / 2, Hh - 1.0]]))[0], 1.0)
    f, C = camera_from_homographies(np.linalg.inv(H), img_size, ref)
    return np.asarray(C[:2], float), float(abs(C[2]))


def ball_ground_point(p_proj: np.ndarray, cam_xy: np.ndarray, cam_h: float, radius: float) -> np.ndarray:
    """The ball centre is `radius` above the paper; its plain projection lands behind it."""
    return cam_xy + (np.asarray(p_proj, float) - cam_xy) * (cam_h - radius) / cam_h


class PawnTracker:
    """Keeps ids of the pawns of one colour (Hungarian matching on pitch distance)."""

    def __init__(self, max_dist_m: float = 8.0, max_missing: int = 30):
        self.max_dist, self.max_missing = max_dist_m, max_missing
        self.tracks: dict[int, dict] = {}
        self.next_id = 1

    def update(self, pts: np.ndarray) -> dict[int, np.ndarray]:
        from scipy.optimize import linear_sum_assignment

        pts = np.asarray(pts, float).reshape(-1, 2)
        ids = list(self.tracks)
        used, matched = set(), set()
        if ids and len(pts):
            prev = np.array([self.tracks[i]["pos"] for i in ids])
            D = np.linalg.norm(prev[:, None] - pts[None], axis=2)
            r, c = linear_sum_assignment(D)
            for a, b in zip(r, c):
                if D[a, b] <= self.max_dist:
                    self.tracks[ids[a]].update(pos=pts[b], missing=0, seen=True)
                    used.add(b)
                    matched.add(ids[a])
        for i in ids:
            if i not in matched:             # hidden (e.g. by a hand): keep the last position
                self.tracks[i]["missing"] += 1
                self.tracks[i]["seen"] = False
        for b in range(len(pts)):
            if b not in used:
                self.tracks[self.next_id] = {"pos": pts[b], "missing": 0, "seen": True}
                self.next_id += 1
        self.tracks = {i: t for i, t in self.tracks.items() if t["missing"] <= self.max_missing}
        return {i: t["pos"] for i, t in self.tracks.items()}


class BallSpeed:
    """Constant-velocity Kalman filter on the ball's pitch position with real time steps."""

    def __init__(self, q: float = 50.0, r: float = 0.25, max_gap_s: float = 0.5):
        self.q, self.r, self.max_gap = q, r, max_gap_s
        self.x = None
        self.P = None
        self.t = None

    def update(self, xy, t: float):
        if xy is None or not np.isfinite(xy).all():
            if self.t is not None and t - self.t > self.max_gap:
                self.x = None
            return None, None
        if self.x is None:
            self.x = np.array([xy[0], xy[1], 0.0, 0.0])
            self.P = np.diag([self.r, self.r, 100.0, 100.0])
            self.t = t
            return self.x[:2].copy(), 0.0
        dt = max(t - self.t, 1e-3)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + self.q * G @ G.T
        Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        S = Hm @ self.P @ Hm.T + self.r * np.eye(2)
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(xy, float) - Hm @ self.x)
        self.P = (np.eye(4) - K @ Hm) @ self.P
        self.t = t
        return self.x[:2].copy(), float(np.hypot(*self.x[2:]))


@dataclass
class TabletopState:
    pawns: dict = field(default_factory=dict)      # (colour, id) -> pitch position
    ball: np.ndarray | None = None                 # filtered ball ground position
    ball_speed: float | None = None                # m/s on the real pitch scale
    blobs: dict = field(default_factory=dict)


class TabletopSession:
    """Everything after the one-off calibration. Call step(frame, t) per frame."""

    def __init__(self, H: np.ndarray, img_size: tuple[int, int], cfg: dict, scale: float):
        self.H, self.img_size, self.cfg = H, img_size, cfg
        self.region = pitch_region(H, img_size, cfg.get("region_margin_m", 6.0))
        self.cam_xy, self.cam_h = camera_on_pitch(H, img_size)
        self.ball_r = cfg["ball_diameter_mm"] / 2 * scale / 1000.0       # paper mm -> pitch m
        self.trackers = {c: PawnTracker(cfg["pawn_max_jump_m"], cfg["pawn_max_missing"]) for c in cfg["pawn_colors"]}
        self.ball = BallSpeed(**cfg.get("ball_kalman", {}))
        self.grid = PitchGrid(1.0)
        self.heat: dict = {}
        self.paths: dict = {}
        self.t_prev = None

    def step(self, img: np.ndarray, t: float) -> TabletopState:
        dt = 0.0 if self.t_prev is None else min(t - self.t_prev, 0.5)
        self.t_prev = t
        blobs = find_blobs(img, self.cfg["colors"], self.region)
        st = TabletopState(blobs=blobs)
        for colour in self.cfg["pawn_colors"]:
            pts = np.array([b.bottom for b in blobs.get(colour, [])]).reshape(-1, 2)
            pitch = apply_homography(self.H, pts) if len(pts) else np.zeros((0, 2))
            pitch = pitch[np.isfinite(pitch).all(1)]
            for pid, pos in self.trackers[colour].update(pitch).items():
                key = (colour, pid)
                st.pawns[key] = pos
                if self.trackers[colour].tracks[pid]["seen"] and dt > 0:
                    self.heat.setdefault(key, HeatmapAccumulator(self.grid)).add(pos[None], weight=dt)
                    self.paths.setdefault(key, []).append(pos.copy())
        balls = blobs.get("ball", [])
        xy = None
        if balls:
            p = apply_homography(self.H, balls[0].centroid[None])[0]
            if np.isfinite(p).all():
                xy = ball_ground_point(p, self.cam_xy, self.cam_h, self.ball_r)
        st.ball, st.ball_speed = self.ball.update(xy, t)
        return st

    def distance(self, key, win: int = 5) -> float:
        """Path length (pitch m) of a pawn, after a short moving average against jitter."""
        p = np.array(self.paths.get(key, []))
        if len(p) < win + 1:
            return 0.0
        k = np.ones(win) / win
        sm = np.column_stack([np.convolve(p[:, i], k, mode="valid") for i in (0, 1)])
        d = np.linalg.norm(np.diff(sm, axis=0), axis=1)
        return float(d[d > 0.05].sum())          # ignore sub-5-cm wobble of a standing pawn

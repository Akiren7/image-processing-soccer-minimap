"""Tabletop demo: per-frame processing for a fixed phone camera above the printed pitch.

The camera does not move, so M1 runs once (calibration) and every frame only needs colour
segmentation, which is fast enough for a live webcam:

1. **Colour segmentation.** HSV thresholds (cv2.inRange; red wraps around hue 0, so it has two
   ranges) for the red and blue pawns and the orange ball, restricted to the printed pitch
   (+ a margin), cleaned with a morphological opening, split into connected components
   (cv2.connectedComponentsWithStats) and filtered by area.
2. **Ground point.** A pawn stands on the paper: the bottom of its blob (like the bottom-centre of
   a player's box) is the front edge of its base, so the base centre is one pawn radius farther
   from the camera. The ball's blob centre is the ball's centre,
   one radius above the paper; with the camera position known from the homography (Zhang,
   calibration/homography.py) the projection is corrected exactly:
       ground = C_xy + (p - C_xy) * (h - r) / h      (camera height h, ball radius r).
3. **Identities.** Pawns of one colour are matched frame to frame by pitch distance (Hungarian
   assignment); a pawn missing for a few frames (hand in the way) keeps its id and position.
4. **Heatmaps and distance.** Each pawn's heatmap accumulates time (dt-weighted, so a slow frame
   does not distort it); distance is the length of its smoothed path.
5. **Ball speed.** A constant-velocity Kalman filter on the ball's pitch position (metres, with
   real time steps) gives the speed in real-pitch m/s (the print is a scaled copy of the pitch)
   and, divided by the scale, on paper in cm/s.

Filters added after the first A4 test (28 Nov: a red-orange ball and the hand were counted as red
pawns, up to 21 red fragments per frame -> 272 pawn ids and a noisy heatmap):
- **Expected size.** The full camera P = K [r1 r2 r3 t] follows from H (Zhang, as for the camera
  position), so a pawn (cylinder of the configured footprint and height, paper mm) or the ball
  (sphere) standing at a blob's ground point can be projected: its convex-hull area in pixels is the
  area a real pawn / ball would have *there*. Blobs far from it (hand fragments, carpet specks, the
  whole hand) are dropped.
- **Fragments.** Blobs of one colour closer than a fraction of the expected pawn width are merged
  before the size test (a highlight or a finger can split a pawn).
- **Ball vs red pawn.** A red blob whose box is mostly orange is the ball; so is a red blob shaped
  like the ball (the red-orange ball turns red in a shadow), which becomes a ball candidate.
- **Confirmation.** A new pawn track is shown, gets an id and counts in the heatmap only after it was
  seen in `pawn_min_hits` frames; an unconfirmed track dies after `pawn_tentative_missing` misses.
- **Ball choice.** Among the size-gated ball blobs the one nearest to the Kalman prediction (within
  `ball_gate_mm` on paper) is used; a far jump is ignored unless it persists (`ball_reacquire`
  frames). The gate is in paper mm: at 1:400 a ball rolling 1 m/s on paper moves 13 pitch m per frame.
Settings: configs/tabletop.yaml -> live; colours can be overridden by configs/tabletop_colors.yaml
(written by scripts/tabletop_colors.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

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
    bbox: np.ndarray | None = None     # image px [x0, y0, x1, y1] (inclusive)


def colour_mask(hsv: np.ndarray, ranges) -> np.ndarray:
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return m


def find_blobs(img: np.ndarray, colors: dict, region: np.ndarray | None = None, open_ksize: int = 3,
               masks: dict | None = None) -> dict:
    """colors: {label: {"ranges": [[lo, hi], ...], "min_area": a, "max_area": b}} (areas in px).
    Returns {label: [Blob, ...]} sorted by area (largest first). masks: if a dict is given, the
    cleaned binary mask of each label is stored in it (and the HSV image as "_hsv")."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if masks is not None:
        masks["_hsv"] = hsv
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
    out = {}
    for label, c in colors.items():
        m = colour_mask(hsv, c["ranges"])
        if region is not None:
            m &= region
        kc = k if not c.get("open_ksize") else cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(c["open_ksize"]), int(c["open_ksize"])))   # e.g. white ball: wipe the lines
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kc)
        if c.get("close_ksize"):           # ball: join the pieces of a perforated / half-shaded ball
            kk = int(c["close_ksize"])
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk)))
        if masks is not None:
            masks[label] = m
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        blobs = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            if not c["min_area"] <= area <= c["max_area"]:
                continue
            x, y, w, h = stats[i, :4]
            cx = cents[i][0]
            blobs.append(Blob(label, np.array(cents[i], float), np.array([cx, y + h - 1.0]), float(area),
                              np.array([x, y, x + w - 1, y + h - 1], float)))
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


def camera_matrix(H: np.ndarray, img_size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Full 3x4 camera P (pitch m with z = x cross y, to image px) implied by H, and the sign of z
    that points from the paper towards the camera ("up"). Same assumptions as
    camera_from_homographies (zero skew, square pixels, principal point at the image centre)."""
    W, Hh = img_size
    G = np.linalg.inv(H)
    ref = np.append(apply_homography(H, np.array([[W / 2, Hh - 1.0]]))[0], 1.0)
    f, C = camera_from_homographies(G, img_size, ref)
    K = np.array([[f, 0, W / 2], [0, f, Hh / 2], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ G
    M = M * 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if M[2] @ ref < 0:
        M = -M
    r1, r2, t = M[:, 0], M[:, 1], M[:, 2]
    P = K @ np.column_stack([r1, r2, np.cross(r1, r2), t])
    return P, float(np.sign(C[2]) or 1.0)


def project_points(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    x = (P @ np.column_stack([X, np.ones(len(X))]).T).T
    return x[:, :2] / x[:, 2:]


def pawn_points(xy, radius_m: float, height_m: float, up: float, n: int = 16) -> np.ndarray:
    """Surface points of a vertical cylinder (a pawn) standing at pitch position xy."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([xy[0] + radius_m * np.cos(a), xy[1] + radius_m * np.sin(a)])
    return np.vstack([np.column_stack([ring, np.zeros(n)]), np.column_stack([ring, np.full(n, up * height_m)])])


def sphere_points(xy, radius_m: float, up: float, n: int = 64) -> np.ndarray:
    """Points on a ball of radius r lying on the paper at pitch position xy (centre r above it)."""
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i      # Fibonacci sphere
    d = np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])
    return np.array([xy[0], xy[1], up * radius_m]) + radius_m * d


def silhouette(P: np.ndarray, X: np.ndarray, with_height: bool = False) -> tuple:
    """(area, width) in pixels of the convex hull of the projected 3D points; with_height: also
    its height (area, width, height)."""
    p = project_points(P, X)
    if not np.isfinite(p).all():
        return (float("nan"),) * (3 if with_height else 2)
    hull = cv2.convexHull(p.astype(np.float32))
    out = (float(cv2.contourArea(hull)), float(np.ptp(p[:, 0])))
    return out + (float(np.ptp(p[:, 1])),) if with_height else out


def merge_fragments(blobs: list, max_gap_px, max_size_px=None) -> list:
    """Merge blobs whose bounding boxes are at most `max_gap_px` apart (scalar or one value per
    blob; a pair uses the larger of its two values), closest pairs first. `max_size_px` ((w, h),
    or one (w, h) per blob; a pair uses the larger) caps the merged box: the pieces of one pawn
    (head and body split by a shadow) are joined, two pawns standing close together in the image
    are not (3 Dec recording: two red pawns one behind the other came out as one).
    Area adds up, centroid is area-weighted, the bottom point is the lowest row of the union at
    the centroid's column."""
    n = len(blobs)
    if n < 2:
        return list(blobs)
    gap = np.broadcast_to(np.asarray(max_gap_px, float), (n,)).copy()
    lim = np.broadcast_to(np.asarray(np.inf if max_size_px is None else max_size_px, float), (n, 2)).copy()
    box = np.array([b.bbox for b in blobs], float)
    groups = [[i] for i in range(n)]
    while len(groups) > 1:
        dx = np.maximum(np.maximum(box[None, :, 0] - box[:, None, 2], box[:, None, 0] - box[None, :, 2]), 0)
        dy = np.maximum(np.maximum(box[None, :, 1] - box[:, None, 3], box[:, None, 1] - box[None, :, 3]), 0)
        d = np.maximum(dx, dy)
        uw = np.maximum(box[:, None, 2], box[None, :, 2]) - np.minimum(box[:, None, 0], box[None, :, 0]) + 1
        uh = np.maximum(box[:, None, 3], box[None, :, 3]) - np.minimum(box[:, None, 1], box[None, :, 1]) + 1
        ok = ((d <= np.maximum(gap[:, None], gap[None, :]))
              & (uw <= np.maximum(lim[:, None, 0], lim[None, :, 0]))
              & (uh <= np.maximum(lim[:, None, 1], lim[None, :, 1])))
        np.fill_diagonal(ok, False)
        if not ok.any():
            break
        i, j = np.unravel_index(np.argmin(np.where(ok, d, np.inf)), d.shape)
        i, j = min(i, j), max(i, j)
        box[i] = [min(box[i, 0], box[j, 0]), min(box[i, 1], box[j, 1]), max(box[i, 2], box[j, 2]), max(box[i, 3], box[j, 3])]
        gap[i], lim[i] = max(gap[i], gap[j]), np.maximum(lim[i], lim[j])
        groups[i] += groups.pop(j)
        box, gap, lim = np.delete(box, j, 0), np.delete(gap, j), np.delete(lim, j, 0)
    out = []
    for g in ([blobs[k] for k in grp] for grp in groups):
        if len(g) == 1:
            out.append(g[0])
            continue
        a = np.array([b.area for b in g])
        c = (np.array([b.centroid for b in g]) * a[:, None]).sum(0) / a.sum()
        bb = np.array([b.bbox for b in g])
        box = np.array([bb[:, 0].min(), bb[:, 1].min(), bb[:, 2].max(), bb[:, 3].max()])
        out.append(Blob(g[0].label, c, np.array([c[0], box[3]]), float(a.sum()), box))
    return sorted(out, key=lambda b: -b.area)


def overlap_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection of two boxes [x0, y0, x1, y1] divided by the smaller box's area."""
    w = min(a[2], b[2]) - max(a[0], b[0]) + 1
    h = min(a[3], b[3]) - max(a[1], b[1]) + 1
    if w <= 0 or h <= 0:
        return 0.0
    area_a = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
    area_b = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return float(w * h / min(area_a, area_b))


class PawnTracker:
    """Keeps ids of the pawns of one colour (Hungarian matching on pitch distance).

    A new track is tentative until it has been matched in `min_hits` frames; only then it gets a
    display id (1, 2, ... in order of confirmation) and is returned. Tentative tracks die after
    `tentative_missing` misses, confirmed ones after `max_missing` (hand in the way).

    With `roster` (the number of pawns of this colour on the table) there are never more ids than
    that. Confirmed tracks never die: a hidden pawn stays at its last position. While all ids are
    taken, a tentative track that has been seen `takeover_hits` times within `settle_m` of one
    place (a pawn put down, not fingers moving about) takes over the id of the nearest hidden
    pawn (one lifted by hand and put down more than `max_dist_m` away); if every pawn is in view it
    stays tentative. The count restarts whenever the track leaves that place: a carried pawn is
    often found while still in the hand (4 Dec play recording: a track born 5 m before the pawn came
    to rest never took the id over when the distance from its first position was used). Without
    the roster, the 3 Dec recording (4 + 4 pawns, one minute of play) handed out 15 red and 22 blue
    ids."""

    def __init__(self, max_dist_m: float = 8.0, max_missing: int = 30, min_hits: int = 1, tentative_missing: int = 2,
                 roster: int | None = None, takeover_hits: int | None = None, settle_m: float = 1.5):
        self.max_dist, self.max_missing = max_dist_m, max_missing
        self.min_hits, self.tentative_missing = min_hits, tentative_missing
        self.roster = roster or None
        self.takeover_hits = takeover_hits or 2 * min_hits
        self.settle_m = settle_m
        self.tracks: dict[int, dict] = {}
        self.next_key = 1
        self.next_id = 1                  # next display id (confirmed tracks)

    def update(self, pts: np.ndarray) -> dict[int, dict]:
        """Returns {display id: track} for confirmed tracks; track = {pos, seen, missing, hits, id}."""
        from scipy.optimize import linear_sum_assignment

        pts = np.asarray(pts, float).reshape(-1, 2)
        keys = list(self.tracks)
        used, matched = set(), set()
        if keys and len(pts):
            prev = np.array([self.tracks[k]["pos"] for k in keys])
            D = np.linalg.norm(prev[:, None] - pts[None], axis=2)
            D = D + np.array([0.0 if self.tracks[k]["id"] else 1e-3 for k in keys])[:, None]  # ties: confirmed first
            r, c = linear_sum_assignment(D)
            for a, b in zip(r, c):
                if D[a, b] <= self.max_dist:
                    t = self.tracks[keys[a]]
                    t.update(pos=pts[b], missing=0, seen=True, hits=t["hits"] + 1)
                    if np.linalg.norm(pts[b] - t["origin"]) > self.settle_m:   # moved on: settles anew here
                        t.update(origin=pts[b].copy(), still=1)
                    else:
                        t["still"] += 1
                    used.add(b)
                    matched.add(keys[a])
        for k in keys:
            if k not in matched:             # hidden (e.g. by a hand): keep the last position
                self.tracks[k]["missing"] += 1
                self.tracks[k]["seen"] = False
        for b in range(len(pts)):
            if b not in used:
                self.tracks[self.next_key] = {"pos": pts[b], "missing": 0, "seen": True, "hits": 1, "id": None,
                                              "origin": pts[b].copy(), "still": 1}
                self.next_key += 1
        for k in sorted(self.tracks, key=lambda k: -self.tracks[k]["hits"]):
            t = self.tracks.get(k)
            if t is None or t["id"] is not None or t["hits"] < self.min_hits:
                continue
            n_ids = sum(1 for u in self.tracks.values() if u["id"])
            if self.roster is None or n_ids < self.roster:
                t["id"] = self.next_id
                self.next_id += 1
                continue
            hidden = [q for q, u in self.tracks.items() if u["id"] and not u["seen"]]
            if hidden and t["still"] >= self.takeover_hits:
                q = min(hidden, key=lambda q: np.linalg.norm(self.tracks[q]["pos"] - t["pos"]))
                t["id"] = self.tracks.pop(q)["id"]   # carried by hand: it is the nearest hidden pawn
        limit = (lambda t: True) if self.roster else (lambda t: t["missing"] <= self.max_missing)
        self.tracks = {k: t for k, t in self.tracks.items()
                       if (limit(t) if t["id"] else t["missing"] <= self.tentative_missing)}
        return {t["id"]: t for t in self.tracks.values() if t["id"]}


class BallSpeed:
    """Constant-velocity Kalman filter on the ball's pitch position with real time steps."""

    def __init__(self, q: float = 50.0, r: float = 0.25, max_gap_s: float = 0.5):
        self.q, self.r, self.max_gap = q, r, max_gap_s
        self.x = None
        self.P = None
        self.t = None

    def predict(self, t: float):
        """Predicted position at time t, or None when the filter is not running."""
        if self.x is None or t - self.t > self.max_gap:
            return None
        return self.x[:2] + self.x[2:] * (t - self.t)

    def reset(self):
        self.x = self.P = self.t = None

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


def load_live_config(tab: dict | None = None, colors_file: str | Path | None = None,
                     ball_color: str | None = None) -> dict:
    """configs/tabletop.yaml -> live, with the ball colour preset (`ball_presets`, orange / white)
    copied into colors.ball and the colour override file (if it exists) merged in. The override
    file holds `colors: {red: {...}, blue: {...}, ball_orange: {...}, ball_white: {...}}` as written
    by scripts/tabletop_colors.py (an old plain `ball` entry counts as orange); colours missing
    there keep the defaults."""
    import yaml

    from ..config import REPO_ROOT, load_config

    tab = tab if tab is not None else load_config("tabletop")
    live = dict(tab["live"])
    live["colors"] = dict(live["colors"])
    ball_color = ball_color or live.get("ball_color", "orange")
    presets = live.get("ball_presets") or {}
    if ball_color in presets:
        live["colors"]["ball"] = dict(presets[ball_color])
    elif "ball" not in live["colors"]:
        raise ValueError(f"unknown ball colour {ball_color!r} (configs/tabletop.yaml -> live.ball_presets)")
    live["ball_color"] = ball_color
    path = Path(colors_file) if colors_file else Path(live.get("colors_file", "configs/tabletop_colors.yaml"))
    if not path.is_absolute():
        path = REPO_ROOT / path
    if path.exists():
        over = dict((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("colors", {}))
        legacy = over.pop("ball", None)
        mine = over.pop(f"ball_{ball_color}", legacy if ball_color == "orange" else None)
        over = {k: v for k, v in over.items() if not k.startswith("ball_")}
        if mine:
            over["ball"] = mine
        live["colors"] = {k: {**live["colors"].get(k, {}), **over.get(k, {})} for k in {**live["colors"], **over}}
        live["_colors_from"] = str(path)
    return live


@dataclass
class TabletopState:
    pawns: dict = field(default_factory=dict)      # (colour, id) -> pitch position (confirmed pawns)
    hidden: set = field(default_factory=set)       # keys of pawns not seen this frame (last position kept)
    ball: np.ndarray | None = None                 # filtered ball ground position
    ball_speed: float | None = None                # m/s on the real pitch scale
    ball_speed_paper: float | None = None          # cm/s on the paper
    ball_measured: bool = False                    # a ball blob was used this frame
    blobs: dict = field(default_factory=dict)      # accepted blobs (after the filters)
    raw_blobs: dict = field(default_factory=dict)  # all colour blobs (before the filters)


class TabletopSession:
    """Everything after the one-off calibration. Call step(frame, t) per frame."""

    def __init__(self, H: np.ndarray, img_size: tuple[int, int], cfg: dict, scale: float):
        self.H, self.img_size, self.cfg, self.scale = H, img_size, cfg, scale
        self.region = pitch_region(H, img_size, cfg.get("region_margin_m", 6.0))
        self.cam_xy, self.cam_h = camera_on_pitch(H, img_size)
        self.P, self.up = camera_matrix(H, img_size)
        ref = apply_homography(np.linalg.inv(H), np.array([[52.5, 34.0]]))[0]
        self.ref = ref if np.isfinite(ref).all() else None
        mm = scale / 1000.0                                                # paper mm -> pitch m
        self.ball_r = cfg["ball_diameter_mm"] / 2 * mm
        self.pawn_r = cfg.get("pawn_diameter_mm", 25) / 2 * mm
        self.pawn_h = cfg.get("pawn_height_mm", 40) * mm
        self.pawn_margin = cfg.get("pawn_margin_mm", 10) * mm
        self.trackers = {c: PawnTracker(cfg["pawn_max_jump_m"], cfg["pawn_max_missing"], cfg.get("pawn_min_hits", 1),
                                        cfg.get("pawn_tentative_missing", 2), cfg.get("pawns_per_colour"),
                                        cfg.get("pawn_takeover_hits"), cfg.get("pawn_settle_m", 1.5))
                         for c in cfg["pawn_colors"]}
        self.ball = BallSpeed(**cfg.get("ball_kalman", {}))
        self.ball_rejects = 0
        self.colors = {k: dict(v) for k, v in cfg["colors"].items()}
        self.ball_kernel = None
        if self.colors.get("ball", {}).get("remove_lines"):
            self.ball_kernel = self.line_removal_kernel()
            self.colors["ball"]["open_ksize"] = self.ball_kernel["ksize"]
        frac = cfg.get("ball_close_frac", 0.0)
        if frac and "ball" in self.colors:
            ball_px = min(self.expected_ball(np.array([x, y]))[1] for x in (0.0, 52.5, 105.0) for y in (0.0, 68.0))
            if np.isfinite(ball_px) and frac * ball_px >= 3:
                self.colors["ball"]["close_ksize"] = int(frac * ball_px) | 1
        self.grid = PitchGrid(1.0)
        self.heat: dict = {}                               # (colour, id) -> time each pawn spent per cell
        self.ball_heat = HeatmapAccumulator(self.grid)     # time the ball (measured) spent per cell
        self.paths: dict = {}
        self.t_prev = None

    # --- geometry and expected sizes -----------------------------------------------------
    def ground(self, p_img) -> np.ndarray:
        return apply_homography(self.H, np.asarray(p_img, float)[None], ref=self.ref)[0]

    def pawn_ground(self, p_img) -> np.ndarray:
        """Base centre of a pawn from the lowest point of its blob: that point is the front edge of
        the base, one pawn radius nearer to the camera."""
        p = self.ground(p_img)
        d = p - self.cam_xy
        n = np.linalg.norm(d)
        return p + self.pawn_r * d / n if np.isfinite(p).all() and n > 0 else p

    def ball_ground(self, p_img) -> np.ndarray:
        p = self.ground(p_img)
        return ball_ground_point(p, self.cam_xy, self.cam_h, self.ball_r) if np.isfinite(p).all() else p

    def expected_pawn(self, ground_xy) -> tuple[float, float]:
        """(area, width) in px of a pawn standing at ground_xy (pitch m)."""
        return silhouette(self.P, pawn_points(ground_xy, self.pawn_r, self.pawn_h, self.up))

    def expected_ball(self, ground_xy) -> tuple[float, float]:
        return silhouette(self.P, sphere_points(ground_xy, self.ball_r, self.up))

    def line_removal_kernel(self) -> dict:
        """Opening kernel (px) for a white ball: wider than a printed line where lines look widest
        (near the camera) and narrower than the ball where it looks smallest (far touchline), so the
        opening wipes the lines and keeps the ball."""
        lw = self.cfg.get("line_width_mm", 3.0) * self.scale / 1000.0       # paper mm -> pitch m
        near_y = 68.0 if self.cam_xy[1] > 34 else 0.0
        far_y = 68.0 - near_y
        pairs = [((52.5, near_y - lw / 2), (52.5, near_y + lw / 2)),        # touchline: width along y
                 ((-lw / 2, near_y), (lw / 2, near_y)), ((105 - lw / 2, near_y), (105 + lw / 2, near_y))]
        line_px = 0.0
        for a, b in pairs:
            q = project_points(self.P, np.array([[*a, 0.0], [*b, 0.0]]))
            if np.isfinite(q).all():
                line_px = max(line_px, float(np.linalg.norm(q[0] - q[1])))
        ball_px = min(self.expected_ball(np.array([x, far_y]))[1] for x in (0.0, 52.5, 105.0))
        k = max(5.0, self.cfg.get("line_kernel_factor", 1.6) * line_px)
        k_max = self.cfg.get("kernel_max_frac", 0.7) * ball_px if np.isfinite(ball_px) else k
        ok = k <= k_max
        k = int(min(k, k_max)) | 1                                          # odd
        return {"ksize": max(k, 3), "line_px": line_px, "ball_px": ball_px, "ok": ok}

    def _ball_shaped(self, b, hsv: np.ndarray, mask: np.ndarray) -> bool:
        """Blob about as wide as the ball at its ground point, not taller than wide, and with a median
        hue (of its mask pixels; 170-179 counted as -10..-1) of at least ball_shape_min_hue. 4 Dec
        play recording, red blobs: the shaded ball 0.77-1.29 x the ball width, height / width
        0.64-1.29; pawns 0.26-0.60 and 0.83-2.42 (5th-95th percentiles). Of the ball-shaped red blobs
        the ball has hue 2-6, pawns lying on their side (3 Dec play recording) -2 to 0."""
        g = self.ball_ground(b.centroid)
        if not np.isfinite(g).all():
            return False
        ew = self.expected_ball(g)[1]
        bw, bh = b.bbox[2] - b.bbox[0] + 1, b.bbox[3] - b.bbox[1] + 1
        if not (np.isfinite(ew) and ew > 0 and bw / ew >= self.cfg.get("ball_shape_min_width", 0.7)
                and bh / bw <= self.cfg.get("ball_shape_max_aspect", 1.35)):
            return False
        x0, y0, x1, y1 = b.bbox.astype(int)
        h = hsv[y0:y1 + 1, x0:x1 + 1, 0][mask[y0:y1 + 1, x0:x1 + 1] > 0].astype(int)
        return h.size > 0 and float(np.median(np.where(h >= 90, h - 180, h))) >= self.cfg.get("ball_shape_min_hue", 1.5)

    def _gate(self, blobs, kind):
        """Merge fragments, then keep blobs whose area is within the configured range of the
        expected area at their ground point. Returns [(blob, ground, area ratio)]."""
        if not blobs:
            return []
        pawn = kind == "pawn"
        exp = self.expected_pawn if pawn else self.expected_ball
        where = (lambda b: self.pawn_ground(b.bottom)) if pawn else (lambda b: self.ball_ground(b.centroid))
        lo, hi = self.cfg.get(f"{kind}_area_range", [0.0, float("inf")])
        frac, fmax = self.cfg.get("merge_gap", 0.3), self.cfg.get("merge_max_size", 1.5)
        pts = pawn_points if pawn else (lambda xy, r, h, up: sphere_points(xy, r, up))
        r, h = (self.pawn_r, self.pawn_h) if pawn else (self.ball_r, 0.0)
        gaps, sizes = [], []
        for b in blobs:
            g = where(b)
            _, w, hh = silhouette(self.P, pts(g, r, h, self.up), with_height=True) if np.isfinite(g).all() else (0, np.nan, np.nan)
            ok = np.isfinite(w) and np.isfinite(hh)
            gaps.append(frac * w if ok else 0.0)
            sizes.append((fmax * w, fmax * hh) if ok else (0.0, 0.0))
        out, m = [], self.pawn_margin
        for b in merge_fragments(blobs, gaps, sizes):
            g = where(b)
            if not np.isfinite(g).all():
                continue
            if pawn and not (-m <= g[0] <= 105 + m and -m <= g[1] <= 68 + m):
                continue
            if not pawn:                           # a ball is round and about as wide as expected there:
                bw, bh = b.bbox[2] - b.bbox[0] + 1, b.bbox[3] - b.bbox[1] + 1   # drops strips of white paper
                ew = exp(g)[1]                     # border or the lines (white ball) of the right area
                wlo, whi = self.cfg.get("ball_width_range", [0.4, 2.0])
                if max(bw, bh) / max(min(bw, bh), 1) > self.cfg.get("ball_max_aspect", 3.0):
                    continue
                if b.area / (bw * bh) < self.cfg.get("ball_min_fill", 0.0):   # a disc fills ~0.79 of its box;
                    continue                                                  # fingers / hand pieces much less
                if np.isfinite(ew) and ew > 0 and not wlo <= bw / ew <= whi:
                    continue
            a = exp(g)[0]
            ratio = b.area / a if a > 0 else np.nan
            if lo <= ratio <= hi:
                out.append((b, g, ratio))
        return out

    # --- per frame -----------------------------------------------------------------------
    def step(self, img: np.ndarray, t: float) -> TabletopState:
        dt = 0.0 if self.t_prev is None else min(t - self.t_prev, 0.5)
        self.t_prev = t
        masks: dict = {}
        raw = find_blobs(img, self.colors, self.region, masks=masks)
        # The red-orange ball in a shadow turns red (hue 8 -> 3 when a body or hand blocks the lamp;
        # 4 Dec recordings): it leaves the orange range and lights up the red mask instead. A red blob
        # shaped like the ball (about as wide as the ball there and not taller than wide; a pawn is
        # half as wide and twice as tall) and still a little orange (a pawn lying on its side has the
        # same shape) is moved to the ball candidates.
        if self.cfg.get("ball_color", "orange") == "orange":
            for colour in self.cfg.get("ball_shape_colours") or []:
                keep = []
                for b in raw.get(colour, []):
                    shaded_ball = self._ball_shaped(b, masks["_hsv"], masks[colour])
                    (raw.setdefault("ball", []) if shaded_ball else keep).append(b)
                raw[colour] = keep
        st = TabletopState(raw_blobs=raw)

        # ball: size gate, then the candidate nearest to the Kalman prediction
        cands = self._gate(raw.get("ball", []), "ball")
        pred = self.ball.predict(t)
        best_size = (lambda: min(cands, key=lambda c: abs(np.log(c[2])))) if cands else None
        chosen = None
        if cands and pred is None:
            chosen = best_size()
        elif cands:
            d = [np.linalg.norm(c[1] - pred) for c in cands]
            i = int(np.argmin(d))
            if d[i] <= self.cfg.get("ball_gate_mm", 60.0) * self.scale / 1000.0:
                chosen, self.ball_rejects = cands[i], 0
            else:
                self.ball_rejects += 1
                if self.ball_rejects >= self.cfg.get("ball_reacquire", 3):   # the ball really is elsewhere
                    self.ball.reset()
                    chosen, self.ball_rejects = best_size(), 0
        st.blobs["ball"] = [chosen[0]] if chosen else []
        st.ball_measured = chosen is not None
        st.ball, st.ball_speed = self.ball.update(chosen[1] if chosen else None, t)
        if st.ball is None and pred is not None:
            st.ball = pred                                  # short gap: show the prediction
        if st.ball_speed is not None:
            st.ball_speed_paper = st.ball_speed / self.scale * 100.0
        if st.ball_measured and st.ball is not None and dt > 0:
            self.ball_heat.add(st.ball[None], weight=dt)

        # pawns. The red-orange ball also lights up the red mask (its holes, its shaded side); a red
        # blob whose box is mostly orange (closed ball mask) is the ball, not a pawn. Measured as a pixel
        # share rather than box overlap: the orange range also catches small specks on the bright edges
        # of red pawns (hue 5-22), and with box overlap every red pawn counted as "on the ball"
        # (3 Dec recording: 4 red pawns found, 0 kept).
        orange = masks.get("ball")
        ii = cv2.integral(orange // 255) if orange is not None and self.cfg.get("drop_on_ball", True) else None
        share = self.cfg.get("ball_share_drop", 0.3)
        for colour in self.cfg["pawn_colors"]:
            blobs = raw.get(colour, [])
            if ii is not None:
                def orange_share(b):
                    x0, y0, x1, y1 = b.bbox.astype(int)
                    n = ii[y1 + 1, x1 + 1] - ii[y0, x1 + 1] - ii[y1 + 1, x0] + ii[y0, x0]
                    return n / ((x1 - x0 + 1) * (y1 - y0 + 1))
                blobs = [b for b in blobs if orange_share(b) < share]
            acc = self._gate(blobs, "pawn")
            st.blobs[colour] = [a[0] for a in acc]
            pitch = np.array([a[1] for a in acc]).reshape(-1, 2)
            for pid, tr in self.trackers[colour].update(pitch).items():
                key = (colour, pid)
                st.pawns[key] = tr["pos"]
                if not tr["seen"]:
                    st.hidden.add(key)
                if tr["seen"] and dt > 0:
                    self.heat.setdefault(key, HeatmapAccumulator(self.grid)).add(tr["pos"][None], weight=dt)
                    self.paths.setdefault(key, []).append(tr["pos"].copy())
        return st

    def distance(self, key) -> float:
        """Path length (pitch m) of a pawn. A standing pawn's position wobbles by a few tenths of a
        metre (shadow and hand change its mask; p90 0.2-0.5 m per frame on 3 Dec) and that added up
        to tens of metres per minute, so the path follows an anchor that moves only once the pawn is
        more than `distance_deadband_m` away from it (hysteresis). Real moves count in full minus
        one dead band; a pawn carried by hand counts the straight line from where it was lifted."""
        p = self.paths.get(key, [])
        if len(p) < 2:
            return 0.0
        dead = self.cfg.get("distance_deadband_m", 1.0)
        anchor, total = np.asarray(p[0], float), 0.0
        for q in p[1:]:
            d = np.asarray(q, float) - anchor
            n = float(np.hypot(*d))
            if n > dead:
                anchor = anchor + d * (1 - dead / n)
                total += n - dead
        return total


# --- HSV range helpers (scripts/tabletop_colors.py) -------------------------------------------
def ranges_from_bounds(h_lo: int, h_hi: int, s_lo: int, s_hi: int, v_lo: int, v_hi: int) -> list:
    """One HSV box as cv2.inRange ranges. h_lo > h_hi means the hue wraps around 0 (red):
    two ranges [h_lo, 179] and [0, h_hi]."""
    if h_lo <= h_hi:
        return [[[h_lo, s_lo, v_lo], [h_hi, s_hi, v_hi]]]
    return [[[h_lo, s_lo, v_lo], [179, s_hi, v_hi]], [[0, s_lo, v_lo], [h_hi, s_hi, v_hi]]]


def bounds_from_ranges(ranges) -> tuple[int, int, int, int, int, int]:
    """Inverse of ranges_from_bounds (a wrapped red pair -> h_lo > h_hi); S and V of the first range."""
    r = [[list(map(int, lo)), list(map(int, hi))] for lo, hi in ranges]
    (lo, hi) = r[0]
    if len(r) == 2:
        a, b = sorted(r, key=lambda x: x[0][0])            # b starts high (e.g. 170), a starts at 0
        if a[0][0] == 0 and b[1][0] == 179:
            return b[0][0], a[1][0], lo[1], hi[1], lo[2], hi[2]
    return lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]


def fit_white_bounds(samples, s_tol: int = 25, v_tol: int = 40, v_min: int = 120) -> tuple[int, int, int, int, int, int]:
    """HSV box for a white object: any hue, saturation up to the highest sample + s_tol, value
    from the lowest sample - v_tol (kept above v_min so grey paper and shadows stay out)."""
    smp = np.asarray(samples, float).reshape(-1, 3)
    s_hi = int(min(255, smp[:, 1].max() + s_tol))
    v_lo = int(max(v_min, smp[:, 2].min() - v_tol))
    return 0, 179, 0, s_hi, v_lo, 255


def fit_hsv_bounds(samples, h_tol: int = 8, s_tol: int = 60, v_tol: int = 80, s_min: int = 60,
                   v_min: int = 40) -> tuple[int, int, int, int, int, int]:
    """HSV box around clicked samples (N, 3), hue handled on the circle (red samples at 2 and 176
    give a wrapped box 168..10). S and V get an upper bound of 255; the lower bounds are kept above
    s_min / v_min so grey paper and dark shadows stay out."""
    smp = np.asarray(samples, float).reshape(-1, 3)
    ang = smp[:, 0] / 180.0 * 2 * np.pi
    mean = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * np.pi) * 180.0
    dev = (smp[:, 0] - mean + 90) % 180 - 90                 # signed hue distance to the circular mean
    h_lo = int(round(mean + dev.min() - h_tol)) % 180
    h_hi = int(round(mean + dev.max() + h_tol)) % 180
    if dev.max() - dev.min() + 2 * h_tol >= 179:
        h_lo, h_hi = 0, 179
    s_lo = int(max(s_min, smp[:, 1].min() - s_tol))
    v_lo = int(max(v_min, smp[:, 2].min() - v_tol))
    return h_lo, h_hi, s_lo, 255, v_lo, 255

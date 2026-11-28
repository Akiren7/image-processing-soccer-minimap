"""Ball tracking on broadcast video and the ball-in-the-air problem.

1. **Image tracking.** A constant-velocity Kalman filter in image pixels follows the ball:
   every frame the detection closest to the prediction (inside a gate, weighted by
   confidence) updates the filter; short gaps are bridged, a long gap ends the track.
   Afterwards gaps of up to `max_gap` frames between two detections are filled by linear
   interpolation (offline, so better than the Kalman prediction alone).
2. **Ground position.** The bottom-centre of the ball box is mapped to the pitch with that
   frame's homography. This is only correct while the ball is on the ground: an airborne
   ball is projected *behind* its true position (error ~ d * z / (h - z) for camera height
   h, horizontal distance d, ball height z).
3. **On the ground or in the air?** Two cheap cues on the projected track:
   * a ball at a player's feet (on the pitch, within `touch_radius_m` of a foot point) is
     on the ground;
   * the projected speed of an airborne ball jumps far above any real ground speed,
     because the projection error grows and shrinks with the height.
   Frames whose smoothed projected speed exceeds `air_speed_mps` (and that are not at a
   player's feet) are marked as flight, and each flight segment is widened to the last /
   first ground frames around it.
4. **Correcting a flight.** Ignoring air drag, the ball's ground shadow moves on a straight
   line at constant speed between take-off and landing. Inside a flight segment the
   projected positions are replaced by this linear interpolation between the ground
   positions just before and just after. A flight without a ground anchor on both sides
   is left uncorrected and marked so that it does not enter the heatmap.
Settings: configs/tracking.yaml -> ball.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import apply_homography

# per-frame status codes
LOST, DETECTED, INTERPOLATED, PREDICTED = 0, 1, 2, 3


@dataclass
class BallTrack:
    xy_img: np.ndarray            # (T, 2) ball bottom-centre in image px (NaN when unknown)
    status: np.ndarray            # (T,) LOST / DETECTED / INTERPOLATED / PREDICTED
    xy_pitch: np.ndarray | None = None   # (T, 2) raw projection to the pitch (m)
    in_air: np.ndarray | None = None     # (T,) frame belongs to a flight segment
    ground_xy: np.ndarray | None = None  # (T, 2) corrected ground position (m), NaN if unusable
    speed_mps: np.ndarray | None = None  # (T,) smoothed projected speed


class _Kalman:
    """Constant-velocity Kalman filter, state (x, y, vx, vy), one step = one frame."""

    def __init__(self, xy, q: float, r: float):
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([r, r, 100.0, 100.0])
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self.Q = q * np.diag([0.25, 0.25, 1.0, 1.0])
        self.R = r * np.eye(2)

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2]

    def update(self, z) -> None:
        S = self.Hm @ self.P @ self.Hm.T + self.R
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, float) - self.Hm @ self.x)
        self.P = (np.eye(4) - K @ self.Hm) @ self.P

    def gate_radius(self, base: float) -> float:
        return base + 2.0 * float(np.sqrt(max(self.P[0, 0], self.P[1, 1])))


def track_ball_image(detections: list, init_conf: float = 0.3, gate_px: float = 40.0, max_gap: int = 10,
                     kalman_q: float = 4.0, kalman_r: float = 4.0, strong_conf: float = 0.45) -> BallTrack:
    """detections[t]: (N, 3) array of (x, y, conf) ball candidates in frame t (x, y = bottom-centre
    of the box, image px), possibly empty. Returns the image track.

    A confident detection (>= strong_conf) outside the gate restarts the track there when the
    candidate inside the gate is weak: otherwise the track can lock onto a false positive
    (a white boot, a line mark) and ignore the real ball for many frames."""
    T = len(detections)
    xy = np.full((T, 2), np.nan)
    status = np.zeros(T, int)
    kf, misses = None, 0
    for t, det in enumerate(detections):
        det = np.asarray(det, float).reshape(-1, 3)
        if kf is None:
            if len(det) and det[:, 2].max() >= init_conf:
                best = det[det[:, 2].argmax()]
                kf, misses = _Kalman(best[:2], kalman_q, kalman_r), 0
                xy[t], status[t] = best[:2], DETECTED
            continue
        pred = kf.predict()
        gate = kf.gate_radius(gate_px)
        chosen = None
        if len(det):
            d = np.linalg.norm(det[:, :2] - pred, axis=1)
            ok = d <= gate
            if ok.any():
                cost = d / gate - det[:, 2]      # near the prediction and confident
                cost[~ok] = np.inf
                chosen = det[int(cost.argmin())]
        strongest = det[int(det[:, 2].argmax())] if len(det) else None
        if (strongest is not None and strongest[2] >= strong_conf
                and (chosen is None or chosen[2] < strong_conf) and np.linalg.norm(strongest[:2] - pred) > gate):
            kf, misses = _Kalman(strongest[:2], kalman_q, kalman_r), 0
            xy[t], status[t] = strongest[:2], DETECTED
        elif chosen is not None:
            kf.update(chosen[:2])
            xy[t], status[t], misses = chosen[:2], DETECTED, 0
        else:
            misses += 1
            if misses > max_gap:
                kf = None                         # track lost; wait for a confident re-detection
            else:
                xy[t], status[t] = pred, PREDICTED
    _interpolate_gaps(xy, status, max_gap)
    return BallTrack(xy, status)


def _interpolate_gaps(xy: np.ndarray, status: np.ndarray, max_gap: int) -> None:
    """Replace Kalman predictions by linear interpolation between detections when the gap is
    short enough; predictions not bridged by a later detection become LOST."""
    det = np.flatnonzero(status == DETECTED)
    bridged = np.zeros(len(status), bool)
    for a, b in zip(det[:-1], det[1:]):
        if 1 < b - a <= max_gap + 1:
            for t in range(a + 1, b):
                w = (t - a) / (b - a)
                xy[t] = (1 - w) * xy[a] + w * xy[b]
                status[t] = INTERPOLATED
                bridged[t] = True
    stray = (status == PREDICTED) & ~bridged
    xy[stray] = np.nan
    status[stray] = LOST


def _smoothed_speed(xy: np.ndarray, fps: float, half_window: int) -> np.ndarray:
    """Speed (units/s) from the displacement over +-half_window frames (NaN-aware)."""
    T = len(xy)
    v = np.full(T, np.nan)
    for t in range(T):
        a, b = max(t - half_window, 0), min(t + half_window, T - 1)
        if b > a and np.isfinite(xy[a]).all() and np.isfinite(xy[b]).all():
            v[t] = np.linalg.norm(xy[b] - xy[a]) * fps / (b - a)
    return v


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Maximal runs [start, end] (inclusive) of True."""
    out, start = [], None
    for t, m in enumerate(mask):
        if m and start is None:
            start = t
        if not m and start is not None:
            out.append((start, t - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def ground_and_air(track: BallTrack, homographies: list, players_pitch: list | None, fps: float,
                   img_size: tuple[int, int], air_speed_mps: float = 30.0, speed_half_window: int = 2,
                   touch_radius_m: float = 1.5, pad_frames: int = 2, merge_gap_frames: int = 30) -> BallTrack:
    """Project the image track to the pitch, mark flight segments and correct them.
    homographies[t]: image->pitch H of frame t (or None); players_pitch[t]: (N, 2) foot points (m)."""
    T = len(track.xy_img)
    W, Hh = img_size
    raw = np.full((T, 2), np.nan)
    for t in range(T):
        H = homographies[t]
        if H is not None and np.isfinite(track.xy_img[t]).all():
            raw[t] = apply_homography(H, track.xy_img[t][None], ref=(W / 2, Hh - 1))[0]
    speed = _smoothed_speed(raw, fps, speed_half_window)
    at_feet = np.zeros(T, bool)
    if players_pitch is not None:
        for t in range(T):
            pp = np.asarray(players_pitch[t], float).reshape(-1, 2)
            if len(pp) and np.isfinite(raw[t]).all():
                at_feet[t] = np.linalg.norm(pp - raw[t], axis=1).min() <= touch_radius_m
    fast = np.nan_to_num(speed, nan=0.0) > air_speed_mps
    in_air = fast & ~at_feet
    # Near the top of a lob the height hardly changes, so the projected speed drops below the
    # threshold and one flight shows up as two fast pieces. Pieces separated by a short gap
    # without a player touch belong to the same flight.
    segs = _segments(in_air)
    for (a1, b1), (a2, b2) in zip(segs[:-1], segs[1:]):
        if a2 - b1 - 1 <= merge_gap_frames and not at_feet[b1 + 1:a2].any():
            in_air[b1 + 1:a2] = True
    # widen each flight: the projection is already off a little before the speed threshold trips
    for a, b in _segments(in_air):
        lo, hi = max(a - pad_frames, 0), min(b + pad_frames, T - 1)
        in_air[lo:hi + 1] = ~at_feet[lo:hi + 1] | in_air[lo:hi + 1]
    ground = raw.copy()
    known = np.isfinite(raw).all(1)
    for a, b in _segments(in_air):
        before = [t for t in range(a - 1, -1, -1) if known[t] and not in_air[t]][:1]
        after = [t for t in range(b + 1, T) if known[t] and not in_air[t]][:1]
        if before and after:
            t0, t1 = before[0], after[0]
            for t in range(a, b + 1):
                w = (t - t0) / (t1 - t0)
                ground[t] = (1 - w) * raw[t0] + w * raw[t1]
        else:
            ground[a:b + 1] = np.nan        # no anchor on one side: unusable for the heatmap
    track.xy_pitch, track.in_air, track.ground_xy, track.speed_mps = raw, in_air, ground, speed
    return track

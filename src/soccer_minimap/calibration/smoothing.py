"""Temporal smoothing of per-frame homographies (hypothesis H2).

A homography is not averaged entry by entry (its scale and sign are arbitrary). Instead it is
represented by where it puts four fixed image points on the pitch (8 numbers in metres):
points in the lower part of the frame, which always shows grass. Smoothing, gating and
holding work on these 8 numbers and the homography is rebuilt from them.

Per frame:
* new H accepted and close to the prediction      -> alpha-beta filter: the state moves towards
  the new H by `alpha` and its velocity (camera pan / zoom) is updated by `beta`; with beta = 0
  this is a plain exponential moving average, which lags behind a panning camera;
* new H far from the prediction (> jump_m)          -> treated as an outlier, unless it
  is confirmed by `reset_after` consecutive homographies that agree with each other (then the
  state was wrong or the camera cut, and the state jumps to them);
* no new H                                          -> the state is carried on (with its velocity,
  decaying) for up to `max_hold` frames, then the frame has no homography.
Settings: configs/calibration.yaml -> smoothing.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..geometry import apply_homography


def anchor_points(img_size: tuple[int, int], top: float = 0.55, bottom: float = 0.95,
                  left: float = 0.1, right: float = 0.9) -> np.ndarray:
    W, H = img_size
    return np.array([[left * W, top * H], [right * W, top * H], [right * W, bottom * H], [left * W, bottom * H]], np.float32)


class HomographySmoother:
    def __init__(self, img_size: tuple[int, int], alpha: float = 0.5, beta: float = 0.2, jump_m: float = 8.0,
                 reset_after: int = 2, max_hold: int = 50, anchors: dict | None = None, confirm_start: bool = True,
                 hold_decay: float = 0.8):
        self.img_size = img_size
        self.P = anchor_points(img_size, **(anchors or {}))
        self.ref = (img_size[0] / 2, img_size[1] - 1)
        self.alpha, self.beta, self.jump_m, self.reset_after, self.max_hold = alpha, beta, jump_m, reset_after, max_hold
        self.hold_decay = hold_decay
        self.vel = np.zeros((4, 2))              # change of the anchors per frame
        self.confirm_start = confirm_start       # start only from two consecutive homographies that agree
        self.state: np.ndarray | None = None     # (4, 2) pitch positions of the anchors
        self.held = 0
        self.pending: list[np.ndarray] = []      # consecutive outliers (or the unconfirmed first H)

    def _encode(self, H: np.ndarray) -> np.ndarray | None:
        q = apply_homography(H, self.P, ref=self.ref)
        return q if np.isfinite(q).all() else None

    def _decode(self) -> np.ndarray:
        return cv2.getPerspectiveTransform(self.P, self.state.astype(np.float32)).astype(float)

    def update(self, H: np.ndarray | None) -> tuple[np.ndarray | None, str]:
        """Feed this frame's homography (None if the calibration failed). Returns the smoothed
        homography (or None) and what happened: new / smoothed / outlier / reset / held / none."""
        q = self._encode(H) if H is not None else None
        if q is not None:
            if self.state is None:
                if self.confirm_start:
                    prev = self.pending[-1] if self.pending else None
                    if prev is None or np.linalg.norm(q - prev, axis=1).mean() > self.jump_m:
                        self.pending = [q]            # wait for a second homography that agrees
                        return None, "tentative"
                    q = 0.5 * (q + prev)
                self.state, self.vel, self.held, self.pending = q, np.zeros((4, 2)), 0, []
                return self._decode(), "new"
            pred = self.state + self.vel
            if np.linalg.norm(q - pred, axis=1).mean() <= self.jump_m:
                r = q - pred
                self.state = pred + self.alpha * r
                self.vel = self.vel + self.beta * r
                self.held, self.pending = 0, []
                return self._decode(), "smoothed"
            # Disagrees with the state: either this H is wrong, or the state is (e.g. it was
            # started from a wrong first frame, or the camera cut). Several recent homographies
            # that agree with each other but not with the state win.
            self.pending.append(q)
            last = self.pending[-self.reset_after:]
            if len(last) >= self.reset_after and all(
                    np.linalg.norm(a - last[-1], axis=1).mean() <= self.jump_m for a in last[:-1]):
                self.state, self.vel, self.held, self.pending = last[-1], np.zeros((4, 2)), 0, []
                return self._decode(), "reset"
            self.pending = last[1 - self.reset_after:] if self.reset_after > 1 else []
            status = "outlier"
        else:
            status = "held"          # pending outliers are kept: frames without H do not clear them
        if self.state is None:
            return None, "none"
        self.held += 1
        if self.held > self.max_hold:
            self.state = None
            return None, "none"
        self.state = self.state + self.vel       # keep following the pan, slowing down
        self.vel = self.vel * self.hold_decay
        return self._decode(), status


def smooth_sequence(homographies: list, img_size, mode: str = "ema", every: int = 1, **kw) -> tuple[list, list]:
    """Apply a strategy to a whole clip.
    mode: "raw" (only frames with their own H), "hold" (last valid H reused, no averaging),
          "ema" (HomographySmoother). every: calibrate only every k-th frame (others = no H)."""
    out, status = [], []
    if mode == "ema":
        sm = HomographySmoother(img_size, **kw)
    elif mode == "hold":
        sm = HomographySmoother(img_size, **{**kw, "alpha": 1.0, "beta": 0.0, "jump_m": 1e9, "confirm_start": False})
    for t, H in enumerate(homographies):
        H = H if t % every == 0 else None
        if mode == "raw":
            out.append(H)
            status.append("new" if H is not None else "none")
        else:
            Hs, s = sm.update(H)
            out.append(Hs)
            status.append(s)
    return out, status

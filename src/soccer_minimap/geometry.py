"""Small homography helpers shared by calibration, projection and evaluation."""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def apply_homography(H: np.ndarray, pts: np.ndarray, return_valid: bool = False, ref=None):
    """Map (N, 2) points with a 3x3 homography.

    A homography is only defined up to scale - including its *sign* - so the sign of
    the homogeneous coordinate w alone says nothing. Whether a point lies on the
    correct side of the horizon (image -> pitch) or in front of the camera
    (pitch -> image) is decided relative to a reference point `ref` that is known to
    be valid (e.g. the bottom-centre pixel of a broadcast frame, which always shows
    grass): a point is valid iff its w has the same sign as w(ref).

    Without `ref`, only points with w == 0 (on the horizon) are invalid.
    Invalid points are returned as NaN.
    """
    H = np.asarray(H, float)
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    w_all = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    w = w_all[:, 2]
    valid = np.abs(w) > _EPS
    if ref is not None:
        w_ref = H[2] @ np.array([ref[0], ref[1], 1.0])
        valid &= np.sign(w) == np.sign(w_ref)
    out = np.full((len(pts), 2), np.nan)
    out[valid] = w_all[valid, :2] / w[valid, None]
    return (out, valid) if return_valid else out


def normalize_homography(H: np.ndarray) -> np.ndarray:
    """Scale H so that H[2, 2] == 1 (when possible)."""
    H = np.asarray(H, float)
    return H / H[2, 2] if abs(H[2, 2]) > _EPS else H

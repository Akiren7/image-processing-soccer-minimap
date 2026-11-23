"""Homography from line correspondences.

Every straight pitch marking lies on an infinite line of constant x ("x-line": goal
lines, halfway line, penalty/goal-area front lines) or constant y ("y-line": touchlines,
penalty/goal-area side lines). If image lines are labelled with the pitch line they
show, every (x-line, y-line) pair gives one point correspondence: the intersection of the
two image lines maps to the pitch point (x, y). This holds for the infinite lines, even
where the painted segments do not actually cross.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..pitch.template import LineSegment, PitchTemplate


def template_axis_lines(template: PitchTemplate) -> dict[str, tuple[str, float]]:
    """Template segment name -> ("x", value) or ("y", value)."""
    out = {}
    for s in template.segments:
        if isinstance(s, LineSegment):
            if abs(s.p1[0] - s.p2[0]) < 1e-9:
                out[s.name] = ("x", float(s.p1[0]))
            elif abs(s.p1[1] - s.p2[1]) < 1e-9:
                out[s.name] = ("y", float(s.p1[1]))
    return out


def axis_values(template: PitchTemplate) -> tuple[list[float], list[float]]:
    """Distinct x values of x-lines and y values of y-lines, sorted."""
    lines = template_axis_lines(template).values()
    xs = sorted({round(v, 6) for a, v in lines if a == "x"})
    ys = sorted({round(v, 6) for a, v in lines if a == "y"})
    return xs, ys


def fit_line(points: np.ndarray) -> np.ndarray:
    """Least-squares line through points -> homogeneous (a, b, c), a^2 + b^2 = 1."""
    vx, vy, x0, y0 = cv2.fitLine(np.asarray(points, np.float32).reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    a, b = -vy, vx
    return np.array([a, b, -(a * x0 + b * y0)], float)


def intersect(l1: np.ndarray, l2: np.ndarray, eps: float = 1e-9):
    p = np.cross(l1, l2)
    return None if abs(p[2]) < eps else p[:2] / p[2]


def correspondences_from_labeled_lines(labeled, img_size, margin: float = 0.5):
    """labeled: list of (image line (a,b,c), axis "x"/"y", pitch value).
    Returns (image points, pitch points) for all x-line / y-line intersections that lie
    within the image enlarged by `margin` (far intersections are numerically unstable)."""
    w, h = img_size
    xl = [(l, v) for l, a, v in labeled if a == "x"]
    yl = [(l, v) for l, a, v in labeled if a == "y"]
    src, dst = [], []
    for lx, vx in xl:
        for ly, vy in yl:
            p = intersect(lx, ly)
            if p is not None and -margin * w <= p[0] <= (1 + margin) * w and -margin * h <= p[1] <= (1 + margin) * h:
                src.append(p)
                dst.append((vx, vy))
    return np.array(src, float).reshape(-1, 2), np.array(dst, float).reshape(-1, 2)


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    return ph[:, :2] / ph[:, 2:3]


def element_residual(elem, p: np.ndarray) -> np.ndarray:
    """Signed distance (m) of pitch points to an infinite template line or a full circle."""
    if isinstance(elem, LineSegment):
        if abs(elem.p1[0] - elem.p2[0]) < 1e-9:
            return p[:, 0] - elem.p1[0]
        return p[:, 1] - elem.p1[1]
    return np.linalg.norm(p - np.asarray(elem.center), axis=1) - elem.radius


def refine_homography(H0: np.ndarray, groups, loss: str = "soft_l1", f_scale_m: float = 0.5):
    """Refine H (image -> pitch) so that annotated image points land on the template
    elements they belong to (point-to-line / point-to-circle distances in metres).
    groups: list of (image points (N, 2), template element). Returns (H, rms in m)."""
    from scipy.optimize import least_squares

    H0 = H0 / H0[2, 2]
    pts = [np.asarray(p, float) for p, _ in groups]
    elems = [e for _, e in groups]

    def residuals(h):
        H = np.append(h, 1.0).reshape(3, 3)
        return np.concatenate([element_residual(e, _project(H, p)) for p, e in zip(pts, elems)])

    sol = least_squares(residuals, H0.ravel()[:8], loss=loss, f_scale=f_scale_m)
    H = np.append(sol.x, 1.0).reshape(3, 3)
    r = residuals(sol.x)
    return H, float(np.sqrt(np.mean(r ** 2)))


def camera_from_homographies(G: np.ndarray, img_size, ref_pitch: np.ndarray | None = None):
    """Camera implied by pitch -> image homographies, assuming zero skew, square pixels and
    the principal point at the image centre (Zhang 2000; Hartley & Zisserman 2004, 8.8).

    G = K [r1 r2 t] up to scale: r1 and r2 must be orthogonal and of equal length, which
    gives two estimates of the focal length f. With f, [r1 r2 t] and the camera centre
    C = -R^T t follow. Pitch axes: x along the length, y across (pointing to the camera
    side for a broadcast view), z = x cross y, so a camera *above* the pitch has C_z < 0.

    G: (n, 3, 3) or (3, 3). ref_pitch: (n, 3) homogeneous pitch points known to be
    visible (fixes the sign of the homography). Returns (f (n,), C (n, 3)); NaN where no
    positive focal length exists."""
    G = np.asarray(G, float)
    single = G.ndim == 2
    G = G[None] if single else G
    w, h = img_size
    T = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])
    A = T @ G
    a, b = A[:, :, 0], A[:, :, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f2a = -(a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]) / (a[:, 2] * b[:, 2])
        f2b = -(a[:, 0] ** 2 + a[:, 1] ** 2 - b[:, 0] ** 2 - b[:, 1] ** 2) / (a[:, 2] ** 2 - b[:, 2] ** 2)
        # the two estimates disagree when one constraint is ill-conditioned (e.g. a view
        # straight along a line family): geometric mean if both are valid, else the valid one
        f2 = np.where((f2a > 0) & (f2b > 0), np.sqrt(np.abs(f2a * f2b)),
                      np.where(f2a > 0, f2a, np.where(f2b > 0, f2b, np.nan)))
        f = np.sqrt(f2)
        M = A / np.stack([f, f, np.ones_like(f)], 1)[:, :, None]
        lam = 2.0 / (np.linalg.norm(M[:, :, 0], axis=1) + np.linalg.norm(M[:, :, 1], axis=1))
        M = M * lam[:, None, None]                     # NaN rows (no valid focal length) stay NaN
    if ref_pitch is None:
        ref_pitch = np.tile([52.5, 34.0, 1.0], (len(G), 1))
    depth = np.einsum("nj,nj->n", M[:, 2], np.asarray(ref_pitch, float).reshape(-1, 3))
    M = M * np.where(depth < 0, -1.0, 1.0)[:, None, None]      # visible point in front of the camera
    r1, r2, t = M[:, :, 0], M[:, :, 1], M[:, :, 2]
    R = np.stack([r1, r2, np.cross(r1, r2)], axis=2)
    C = -np.einsum("nji,nj->ni", R, t)
    return (f[0], C[0]) if single else (f, C)


def plausible_camera(G: np.ndarray, img_size, ref_pitch, cfg: dict) -> np.ndarray:
    """Boolean mask: hypotheses whose implied camera is a plausible broadcast camera -
    elevated (height in [min_height_m, max_height_m]) and on the near side of the pitch
    (C_y >= min_y_m, C_x within x_range_m). Wrong line assignments typically put the camera
    inside the pitch, under the ground or hundreds of metres away."""
    f, C = camera_from_homographies(G, img_size, ref_pitch)
    height = -C[:, 2]
    ok = np.isfinite(f) & np.isfinite(C).all(1)
    ok &= (height >= cfg["min_height_m"]) & (height <= cfg["max_height_m"]) & (C[:, 1] >= cfg["min_y_m"])
    ok &= (C[:, 0] >= cfg["x_range_m"][0]) & (C[:, 0] <= cfg["x_range_m"][1])
    return ok


def homography_from_labeled_lines(labeled, img_size, margin: float = 0.5, ransac_m: float | None = None):
    """H (image px -> pitch m) from labelled lines. Needs at least two distinct x-lines
    and two distinct y-lines (otherwise the points are collinear). Returns (H or None, n)."""
    xs = {round(v, 3) for _, a, v in labeled if a == "x"}
    ys = {round(v, 3) for _, a, v in labeled if a == "y"}
    if len(xs) < 2 or len(ys) < 2:
        return None, 0
    src, dst = correspondences_from_labeled_lines(labeled, img_size, margin)
    if len(src) < 4 or len(np.unique(np.round(dst, 3), axis=0)) < 4:
        return None, len(src)
    method = (cv2.RANSAC, ransac_m) if ransac_m else (0, 0)
    H, _ = cv2.findHomography(src, dst, method[0], method[1])
    return H, len(src)

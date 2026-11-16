"""M1 - centre circle: ellipse detection from Hough segments and circle-based hypotheses.

In midfield views the halfway line is the only line across the pitch, so no 2 + 2 line
hypothesis exists (two across-lines are needed). The centre circle fills the gap: a circle
images to an ellipse (a conic C, p^T C p = 0), and together with the halfway line L it fixes
the homography up to one parameter.

Ellipse detection. The probabilistic Hough transform already splits the circle into many
short segments while most player clutter is gone (segments need >= min_line_length px), so
the ellipse is fitted to *segments* with RANSAC: 3 random segments -> 6 end points -> a conic
by linear least squares; inliers are segments that are chords of the conic (both end points
within tol_px, Sampson distance; the mid point may deviate by the arc's sagitta). A valid
centre circle must be a flat, roughly horizontal ellipse whose visible perimeter is covered
well by inliers.

Hypotheses (projective geometry, Hartley & Zisserman 2004, ch. 2):
* L meets the ellipse at P_far and P_near = images of (52.5, 34 -/+ 9.15);
* the image O of the circle centre lies on L between them; its polar line C O is the
  vanishing line (image of the line at infinity), because pole and polar are preserved by
  a homography and the centre is the pole of the line at infinity of a circle;
* the vanishing line meets L at V, the vanishing point of the across-the-pitch direction;
  the polar of V is the image of the diameter y = 34, which meets the ellipse at the images
  of (52.5 -/+ 9.15, 34).
These 4 points give H. O itself is unknown: it is sampled along L (scoring decides), and
fixed exactly when a touchline crosses L (cross-ratio of 3 known points on L).
"""
from __future__ import annotations

import cv2
import numpy as np

from .homography import intersect


# ----------------------------------------------------------------------------- conics
def conic_matrix(c: np.ndarray) -> np.ndarray:
    """(a, b, c, d, e, f) of a x^2 + b xy + c y^2 + d x + e y + f = 0 -> symmetric 3x3."""
    a, b, cc, d, e, f = c
    return np.array([[a, b / 2, d / 2], [b / 2, cc, e / 2], [d / 2, e / 2, f]], float)


def _fit_conics(P: np.ndarray) -> np.ndarray:
    """Batched algebraic conic fit: P (k, m, 2) with m >= 5 -> (k, 6) unit coefficient vectors."""
    x, y = P[..., 0], P[..., 1]
    A = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], -1)
    return np.linalg.svd(A)[2][..., -1, :]


def _sampson(c: np.ndarray, P: np.ndarray) -> np.ndarray:
    """First-order geometric distance of points P (m, 2) to conics c (k, 6) -> (k, m)."""
    a, b, cc, d, e, f = (c[:, k:k + 1] for k in range(6))
    x, y = P[None, :, 0], P[None, :, 1]
    F = a * x * x + b * x * y + cc * y * y + d * x + e * y + f
    gx, gy = 2 * a * x + b * y + d, b * x + 2 * cc * y + e
    return np.abs(F) / np.sqrt(gx * gx + gy * gy + 1e-18)


def ellipse_geometry(c: np.ndarray):
    """Conic coefficients -> (centre (2,), semi-major, semi-minor, angle of the major axis in
    degrees) or None if the conic is not a real ellipse."""
    a, b, cc, d, e, f = c
    if b * b - 4 * a * cc >= 0:
        return None
    ctr = np.linalg.solve([[2 * a, b], [b, 2 * cc]], [-d, -e])
    f0 = a * ctr[0] ** 2 + b * ctr[0] * ctr[1] + cc * ctr[1] ** 2 + d * ctr[0] + e * ctr[1] + f
    ev, evec = np.linalg.eigh(np.array([[a, b / 2], [b / 2, cc]]))
    if np.any(-f0 / ev <= 0):
        return None
    ax = np.sqrt(-f0 / ev)
    i = int(np.argmax(ax))
    return ctr, float(ax[i]), float(ax[1 - i]), float(np.degrees(np.arctan2(evec[1, i], evec[0, i])))


def intersect_line_conic(line: np.ndarray, C: np.ndarray) -> list[np.ndarray]:
    """Real intersection points (pixels) of a homogeneous line with a conic matrix."""
    l = np.asarray(line, float) / np.hypot(line[0], line[1])
    p0 = np.array([-l[0] * l[2], -l[1] * l[2], 1.0])        # foot of the perpendicular from the origin
    d = np.array([l[1], -l[0], 0.0])
    A, B, Cc = d @ C @ d, 2 * d @ C @ p0, p0 @ C @ p0
    disc = B * B - 4 * A * Cc
    if abs(A) < 1e-15 or disc <= 0:
        return []
    r = np.sqrt(disc)
    return [(p0 + t * d)[:2] for t in ((-B - r) / (2 * A), (-B + r) / (2 * A))]


# ----------------------------------------------------------------------------- detection
def detect_ellipse(segs: np.ndarray, img_size, cfg: dict, mask: np.ndarray | None = None, seed: int = 0):
    """RANSAC ellipse (centre circle candidate) from Hough segments. Returns a dict with the
    conic matrix C (pixel coordinates), geometry, inlier points / segment ids and coverage,
    or None."""
    w, h = img_size
    segs = np.asarray(segs, float).reshape(-1, 4)
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    if len(segs) < 3:
        return None
    s, c0 = w / 2.0, np.array([w / 2.0, h / 2.0])           # normalised coordinates: conditioning
    n_seg = len(segs)
    ends = (segs.reshape(-1, 2, 2) - c0) / s                  # (n_seg, 2, 2)
    E = ends.reshape(-1, 2)                                   # end points: on the curve
    M = ends.mean(1)                                          # mid points: off by the chord's sagitta
    rng = np.random.default_rng(seed)
    iters = cfg.get("ransac_iters", 1500)
    trip = np.array([rng.choice(n_seg, 3, replace=False) for _ in range(iters)])
    coef = _fit_conics(ends[trip].reshape(iters, 6, 2))
    # cheap geometric test first: collinear segments (e.g. a touchline split into pieces) fit
    # degenerate, needle-thin ellipses that would otherwise collect the most support
    coef = coef[_plausible_ellipses(coef, s, (w, h), cfg)]
    if not len(coef):
        return None
    best = None
    for k in range(0, len(coef), 500):
        seg_in = _segment_inliers(coef[k:k + 500], E, M, s, cfg)
        score = seg_in.astype(float) @ lengths
        for j in np.argsort(-score)[:10]:
            if score[j] <= (best["support_px"] if best else 0):
                break
            cand = _accept(coef[k + j], seg_in[j], segs, lengths, E, M, s, c0, (w, h), cfg, mask)
            if cand is not None and (best is None or cand["support_px"] > best["support_px"]):
                best = cand
    return best


def _plausible_ellipses(coef: np.ndarray, s: float, img_size, cfg: dict) -> np.ndarray:
    """Vectorised geometry test of conics (k, 6) in normalised coordinates: real ellipse,
    semi-major axis, axis ratio and tilt within the configured limits, centre near the image."""
    a, b, c, d, e, f = coef.T
    det = 4 * a * c - b * b
    ok = det > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        cx = (b * e - 2 * c * d) / det
        cy = (b * d - 2 * a * e) / det
        f0 = a * cx ** 2 + b * cx * cy + c * cy ** 2 + d * cx + e * cy + f
        tr, dif = (a + c) / 2, np.sqrt(((a - c) / 2) ** 2 + (b / 2) ** 2)
        l1, l2 = tr - dif, tr + dif                           # eigenvalues of [[a, b/2], [b/2, c]]
        A, B = np.sqrt(-f0 / l1), np.sqrt(-f0 / l2)          # semi-axes (A along l1's eigenvector)
        swap = A < B
        A, B = np.where(swap, B, A), np.where(swap, A, B)
        # eigenvector of l1: (b/2, l1 - a); of l2: (b/2, l2 - a)
        lam = np.where(swap, l2, l1)
        ang = np.degrees(np.arctan2(lam - a, b / 2))
        w, h = img_size
        tilt = np.abs(((ang + 90) % 180) - 90)
        ok &= np.isfinite(A) & np.isfinite(B) & (A * s >= cfg["min_axis_frac"] * w) & (A * s <= cfg["max_axis_frac"] * w)
        ok &= (B / A >= cfg["min_ratio"]) & (B / A <= cfg["max_ratio"]) & (tilt <= cfg["max_tilt_deg"])
        ok &= (np.abs(cx) < 2) & (np.abs(cy) < 2)           # centre within ~1.5 image widths of the centre
    return np.nan_to_num(ok, nan=False).astype(bool)


def _segment_inliers(coef, E, M, s, cfg):
    """A Hough segment is a chord of the curve: both end points within tol_px of the conic
    and the mid point within mid_tol_px (allows the sagitta of a curved arc). -> (K, n_seg)."""
    dE = _sampson(coef, E).reshape(len(coef), -1, 2) * s
    dM = _sampson(coef, M) * s
    return (dE.max(2) < cfg.get("tol_px", 2.0)) & (dM < cfg.get("mid_tol_px", 6.0))


def _accept(coef, seg_in, segs, lengths, E, M, s, c0, img_size, cfg, mask):
    """Refit on the inlier segments and test the ellipse geometry and perimeter coverage."""
    if seg_in.sum() < cfg.get("min_segments", 3):
        return None
    coef = _fit_conics(E.reshape(-1, 2, 2)[seg_in].reshape(1, -1, 2))[0]
    seg_in = _segment_inliers(coef[None], E, M, s, cfg)[0]
    if seg_in.sum() < cfg.get("min_segments", 3):
        return None
    P_in = E.reshape(-1, 2, 2)[seg_in].reshape(-1, 2)
    geo = ellipse_geometry(coef)
    if geo is None:
        return None
    ctr, A, B, ang = geo
    w, h = img_size
    A_px, B_px = A * s, B * s
    tilt = abs(((ang + 90) % 180) - 90)
    if not (cfg["min_axis_frac"] * w <= A_px <= cfg["max_axis_frac"] * w and cfg["min_ratio"] <= B / A <= cfg["max_ratio"]
            and tilt <= cfg["max_tilt_deg"]):
        return None
    # coverage: share of the *visible* perimeter (inside the image / pitch mask) with inliers
    nb = 36
    th = np.linspace(-np.pi, np.pi, nb, endpoint=False) + np.pi / nb
    r = np.radians(ang)
    Rm = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    per = (np.c_[A * np.cos(th), B * np.sin(th)] @ Rm.T + ctr) * s + c0
    vis = (per[:, 0] >= 0) & (per[:, 0] < w) & (per[:, 1] >= 0) & (per[:, 1] < h)
    if mask is not None:
        vi = vis.copy()
        q = np.clip(per[vi].astype(int), 0, [w - 1, h - 1])
        vis[vi] = mask[q[:, 1], q[:, 0]] > 0
    if vis.sum() < nb // 3:
        return None
    q = (np.vstack([P_in, M[seg_in]]) - ctr) @ Rm             # ellipse frame
    ang_in = np.arctan2(q[:, 1] / B, q[:, 0] / A)
    bins = np.unique(np.clip(((ang_in + np.pi) / (2 * np.pi) * nb).astype(int), 0, nb - 1))
    coverage = np.isin(np.where(vis)[0], bins).mean()
    if coverage < cfg["min_coverage"]:
        return None
    T = np.array([[1 / s, 0, -c0[0] / s], [0, 1 / s, -c0[1] / s], [0, 0, 1.0]])
    return {"C": T.T @ conic_matrix(coef) @ T, "centre": ctr * s + c0, "axes": (A_px, B_px), "angle": ang,
            "coverage": float(coverage), "support_px": float(lengths[seg_in].sum()), "seg_ids": np.where(seg_in)[0],
            "points": P_in * s + c0}


# ----------------------------------------------------------------------------- hypotheses
def circle_hypotheses(ell: dict, lines: list[dict], template, img_size, cfg: dict):
    """Pitch -> image homographies from the ellipse + a halfway-line candidate (+ touchline).
    Returns (G (n, 3, 3), ref pitch points (n, 3), index of the halfway line per hypothesis)."""
    circ = next(a for a in template.arcs if a.name == "centre_circle")
    (cx, cy), r = circ.center, circ.radius
    W = template.dims.width
    C = ell["C"]
    ctr = ell["centre"]
    A_px, B_px = ell["axes"]
    major = np.array([np.cos(np.radians(ell["angle"])), np.sin(np.radians(ell["angle"]))])
    pitch4 = np.array([[cx, cy - r], [cx, cy + r], [cx - r, cy], [cx + r, cy]], np.float32)
    G, refs, which = [], [], []
    for li, L in enumerate(lines):
        n = L["line"][:2] / np.hypot(*L["line"][:2])
        d_dir = np.array([n[1], -n[0]])
        if abs(d_dir @ major) > np.cos(np.radians(cfg.get("min_cross_angle_deg", 30))):
            continue                                            # nearly parallel to the major axis
        pts = intersect_line_conic(L["line"], C)
        if len(pts) != 2:
            continue
        # the halfway line passes through the image of the circle centre, which is close to
        # the ellipse centre: offset relative to the ellipse half-width across L
        Mi = np.linalg.inv(np.array([[np.cos(np.radians(ell["angle"])), -np.sin(np.radians(ell["angle"]))],
                                     [np.sin(np.radians(ell["angle"])), np.cos(np.radians(ell["angle"]))]]))
        nn = Mi @ n
        half_w = np.sqrt((A_px * nn[0]) ** 2 + (B_px * nn[1]) ** 2)
        if abs(L["line"] @ [*ctr, 1.0]) / np.hypot(*L["line"][:2]) > cfg.get("max_centre_offset", 0.35) * half_w:
            continue
        p_far, p_near = sorted(pts, key=lambda p: p[1])
        u = p_near - p_far
        chord = np.linalg.norm(u)
        u = u / chord
        os_ = [p_far + t * (p_near - p_far) for t in np.linspace(*cfg.get("centre_t_range", (0.25, 0.5)),
                                                                 cfg.get("centre_samples", 11))]
        # exact centre from a touchline crossing L: 1-D projectivity s(y) on L from 3 points
        for lj, T in enumerate(lines):
            if lj == li:
                continue
            q = intersect(L["line"], T["line"])
            if q is None:
                continue
            sq = (q - p_far) @ u
            if sq < -0.05 * chord:
                y_t = 0.0                                       # crosses above the circle: far touchline
            elif sq > 1.05 * chord:
                y_t = W                                         # below: near touchline
            else:
                continue
            ys = np.array([cy - r, cy + r, y_t])
            ss = np.array([0.0, chord, sq])
            # s (c y + 1) = a y + b   ->   [y, 1, -y s] (a, b, c) = s
            try:
                a_, b_, c_ = np.linalg.solve(np.c_[ys, np.ones(3), -ys * ss], ss)
            except np.linalg.LinAlgError:
                continue
            s_c = (a_ * cy + b_) / (c_ * cy + 1)
            if 0.05 * chord < s_c < 0.95 * chord:
                os_.append(p_far + s_c * u)
        for O in os_:
            vline = C @ np.array([*O, 1.0])                     # polar of O = vanishing line
            V = np.cross(vline, L["line"])                      # across-pitch vanishing point
            e = intersect_line_conic(C @ V, C)                  # polar of V = image of y = 34
            if len(e) != 2:
                continue
            e_l, e_r = sorted(e, key=lambda p: p[0])
            img4 = np.array([p_far, p_near, e_l, e_r], np.float32)
            G.append(cv2.getPerspectiveTransform(pitch4, img4))
            refs.append([cx, cy, 1.0])
            which.append(li)
    if not G:
        return np.zeros((0, 3, 3)), np.zeros((0, 3)), np.zeros(0, int)
    return np.array(G), np.array(refs), np.array(which)

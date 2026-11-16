"""M1 - classical pitch calibration, part 2: from Hough segments to a homography.

1. merge_segments     Hough segments -> pitch-line candidates. Canny gives two parallel
                      edges per painted line and Hough splits lines at occlusions, so
                      collinear segments are merged and a line is re-fitted to them.
2. centre circle      RANSAC ellipse on the segments (centre_circle.py). Segments on the
                      ellipse are removed from the line candidates (a circle is split into
                      many short, nearly straight pieces that would otherwise act as lines).
3. families           lines run along the pitch length ("y-lines": touchlines, box sides) or
                      across it ("x-lines": goal lines, halfway line, box fronts). They are NOT
                      separated by image angle - near a goal both kinds look almost horizontal -
                      but by geometry: pitch-parallel lines meet at a vanishing point far outside
                      the image, while an along-line and an across-line cross inside it.
4. hypotheses         (a) pick 2 + 2 lines that satisfy this and assign them to 2 template
                      y-values and 2 template x-values (respecting the image order); the 4
                      intersections give a homography for each assignment. (b) midfield views
                      have a single across-line: halfway line + centre-circle ellipse.
5. camera prior       every hypothesis implies a camera (focal length, position). Hypotheses
                      whose camera is not an elevated camera on the near side of the pitch are
                      dropped before scoring (homography.plausible_camera).
6. score              forward: project the template and count image cells where it lands on
                      line evidence vs on grass without evidence; backward: share of evidence
                      pixels that the template explains. Score = F1 of the two, in [0, 100].
7. refine             label every detected line (and the ellipse) with the best hypotheses,
                      re-estimate H from all labelled-line intersections (RANSAC) and refine it
                      with all points of the labelled lines and the circle (least squares, m).
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np

from ..pitch.template import PitchTemplate
from .centre_circle import circle_hypotheses, detect_ellipse
from .homography import (axis_values, fit_line, homography_from_labeled_lines, intersect, plausible_camera,
                         refine_homography, template_axis_lines)


# ----------------------------------------------------------------------------- lines
def merge_segments(segs: np.ndarray, angle_tol_deg: float, dist_tol_px: float, min_length_px: float) -> list[dict]:
    """Greedy clustering of collinear segments (longest first). Returns lines as dicts with
    the homogeneous line, its angle in [0, 180) degrees, total segment length, sample
    points and the ids of the member segments."""
    segs = np.asarray(segs, float).reshape(-1, 4)
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    clusters: list[dict] = []
    for i in np.argsort(-lengths):
        p1, p2 = segs[i, :2], segs[i, 2:]
        theta = np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0
        n = max(2, int(lengths[i] / 10) + 1)                 # sample points: weight ~ length
        pts = p1 + np.linspace(0, 1, n)[:, None] * (p2 - p1)
        for c in clusters:
            d_theta = abs(theta - c["angle"])
            d_theta = min(d_theta, 180.0 - d_theta)
            if d_theta < angle_tol_deg and max(abs(c["line"] @ [*p1, 1.0]), abs(c["line"] @ [*p2, 1.0])) < dist_tol_px:
                c["pts"] = np.vstack([c["pts"], pts])
                c["length"] += lengths[i]
                c["segs"].append(int(i))
                c["line"] = fit_line(c["pts"])
                c["angle"] = np.degrees(np.arctan2(c["line"][0], -c["line"][1])) % 180.0
                break
        else:
            clusters.append({"pts": pts, "length": lengths[i], "line": fit_line(pts), "angle": theta, "segs": [int(i)]})
    return sorted([c for c in clusters if c["length"] >= min_length_px], key=lambda c: -c["length"])


# ----------------------------------------------------------------------------- scoring
def _count_unique(cells: np.ndarray) -> np.ndarray:
    """Number of distinct non-negative ids per row."""
    s = np.sort(cells, axis=1)
    new = np.c_[s[:, :1] >= 0, (s[:, 1:] != s[:, :-1]) & (s[:, 1:] >= 0)]
    return new.sum(1)


def _score_hypotheses(G: np.ndarray, refs: np.ndarray, samples: np.ndarray, dist: np.ndarray,
                      mask: np.ndarray, tol_px: float, cell_px: int = 3):
    """Forward term for pitch->image homographies G (n, 3, 3): numbers of distinct image
    cells (cell_px x cell_px) where the projected template lands on evidence / on grass
    without evidence. Cells rather than template points: a degenerate homography that
    squeezes the whole template onto one image line would otherwise put hundreds of
    template points on the same few edge pixels."""
    h, w = dist.shape
    P = np.c_[samples, np.ones(len(samples))].T                       # (3, M)
    proj = G @ P                                                       # (n, 3, M)
    w_ref = np.einsum("nij,nj->ni", G, refs)[:, 2:3]                   # sign of a valid point
    valid = proj[:, 2] * np.sign(w_ref) > 1e-9
    with np.errstate(divide="ignore", invalid="ignore"):
        u = proj[:, 0] / proj[:, 2]
        v = proj[:, 1] / proj[:, 2]
    inside = valid & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ui = np.clip(np.nan_to_num(u, nan=-1).astype(int), 0, w - 1)
    vi = np.clip(np.nan_to_num(v, nan=-1).astype(int), 0, h - 1)
    inside &= mask[vi, ui] > 0
    matched = inside & (dist[vi, ui] <= tol_px)
    cell = (vi // cell_px) * (w // cell_px + 1) + ui // cell_px
    n_m = _count_unique(np.where(matched, cell, -1))
    n_un = _count_unique(np.where(inside & ~matched, cell, -1))
    return n_m, n_un


def _explained(H_img2pitch: np.ndarray, ev_pts: np.ndarray, ref_img: np.ndarray, X, Y, circles,
               tol_m: float | None = None, tol_px: float | None = None):
    """Backward term: share of evidence pixels that a hypothesis explains, i.e. that map
    (image -> pitch) close to a template line (infinite x/y lines) or circle.

    The distance d (m) is measured on the pitch. With tol_px it is converted to pixels with
    the local scale of the homography: |det J| = |det H| / |w|^3 is the area (m^2) of one
    pixel at that point, so d_px = d / sqrt(|det J|). A fixed tolerance in metres would favour
    hypotheses that shrink the pitch (more pixels per metre -> more evidence explained by chance)."""
    P = np.c_[ev_pts, np.ones(len(ev_pts))].T
    pr = H_img2pitch @ P                                               # (n, 3, E)
    w_ref = np.einsum("nij,j->ni", H_img2pitch, ref_img)[:, 2:3]
    valid = pr[:, 2] * np.sign(w_ref) > 1e-9
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = pr[:, 0] / pr[:, 2], pr[:, 1] / pr[:, 2]
        d = np.minimum(np.min(np.abs(x[..., None] - np.asarray(X)), -1), np.min(np.abs(y[..., None] - np.asarray(Y)), -1))
        for (cx, cy, r) in circles:
            d = np.minimum(d, np.abs(np.hypot(x - cx, y - cy) - r))
        if tol_px is not None:
            m_per_px = np.sqrt(np.abs(np.linalg.det(H_img2pitch))[:, None] / np.abs(pr[:, 2]) ** 3)
            d, tol = d / m_per_px, tol_px
        else:
            tol = tol_m
    inside_pitch = (x > -3) & (x < 108) & (y > -3) & (y < 71)
    return (valid & inside_pitch & (np.nan_to_num(d, nan=1e9) <= tol)).mean(1)


def _combined(n_m, n_un, explained, penalty):
    """F1 of forward precision (projected template lies on evidence) and backward recall
    (evidence is explained by the template), in [0, 100]."""
    fwd = n_m / np.maximum(n_m + penalty * n_un, 1)
    return 100 * 2 * fwd * explained / np.maximum(fwd + explained, 1e-9)


def score_hypotheses(G: np.ndarray, refs: np.ndarray, ctx: dict, chunk: int = 2048) -> np.ndarray:
    """Score of pitch->image homographies G (n, 3, 3) with visible pitch points refs (n, 3)."""
    h, w = ctx["dist"].shape
    ref_img = np.array([w / 2, h - 1, 1.0])          # bottom-centre pixel always shows grass
    out = []
    for i in range(0, len(G), chunk):
        Gc = G[i:i + chunk]
        n_m, n_un = _score_hypotheses(Gc, refs[i:i + chunk], ctx["samples"], ctx["dist"], ctx["mask"], ctx["tol_px"])
        ex = _explained(np.linalg.inv(Gc), ctx["ev"], ref_img, ctx["X"], ctx["Y"], ctx["circles"], ctx["tol_m"],
                        ctx.get("tol_px_back"))
        out.append(_combined(n_m, n_un, ex, ctx["penalty"]))
    return np.concatenate(out) if out else np.zeros(0)


def score_homography(H_img2pitch: np.ndarray, ctx: dict) -> float:
    h, w = ctx["dist"].shape
    ref_pitch = np.c_[cv2.perspectiveTransform(np.array([[[w / 2, h - 1]]], np.float64), H_img2pitch)[0], 1.0]
    return float(score_hypotheses(np.linalg.inv(H_img2pitch)[None], ref_pitch, ctx)[0])


# ----------------------------------------------------------------------------- hypotheses
_UNIT = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.float32)


def _assignments(X, Y):
    """All (x1 < x2, y1 < y2) template assignments: pitch -> unit-square maps (k, 3, 3) and
    the centre of each pitch rectangle (k, 3)."""
    S, refs = [], []
    for (y1, y2) in itertools.combinations(Y, 2):
        for (x1, x2) in itertools.combinations(X, 2):
            pitch4 = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]], np.float32)
            S.append(cv2.getPerspectiveTransform(pitch4, _UNIT))
            refs.append([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
    return np.array(S), np.array(refs)


def line_hypotheses(cand: list[dict], X, Y, img_size, cfg: dict):
    """2 + 2 line hypotheses (see module docstring). Returns G (n, 3, 3) pitch -> image,
    refs (n, 3) and the number of line quadruples."""
    w, h = img_size
    m = cfg.get("intersection_margin", 0.5)
    center, diag = np.array([w / 2, h / 2]), float(np.hypot(w, h))

    def near_image(p):
        return p is not None and -m * w <= p[0] <= (1 + m) * w and -m * h <= p[1] <= (1 + m) * h

    n = len(cand)
    # pitch-parallel lines meet at a vanishing point far outside the image (or never)
    same = np.zeros((n, n), bool)
    for i, j in itertools.combinations(range(n), 2):
        p = intersect(cand[i]["line"], cand[j]["line"])
        same[i, j] = same[j, i] = p is None or np.linalg.norm(p - center) > cfg["vanishing_min_dist"] * diag
    quads = []
    for ia, ib in itertools.combinations(range(n), 2):
        if not same[ia, ib]:
            continue
        for ic, id_ in itertools.combinations([k for k in range(n) if k not in (ia, ib)], 2):
            if not same[ic, id_]:
                continue
            a1, a2, b1, b2 = cand[ia]["line"], cand[ib]["line"], cand[ic]["line"], cand[id_]["line"]
            q = {(i, j): intersect(ya, xb) for i, ya in enumerate((a1, a2)) for j, xb in enumerate((b1, b2))}
            if not all(near_image(p) for p in q.values()):
                continue
            # image order from the intersections: "along" lines top -> bottom (pitch y up),
            # "across" lines left -> right (pitch x up)
            (i1, i2) = sorted((0, 1), key=lambda i: q[(i, 0)][1] + q[(i, 1)][1])
            (j1, j2) = sorted((0, 1), key=lambda j: q[(0, j)][0] + q[(1, j)][0])
            img4 = np.array([q[(i1, j1)], q[(i1, j2)], q[(i2, j1)], q[(i2, j2)]], np.float32)
            quads.append(cv2.getPerspectiveTransform(_UNIT, img4))
    if not quads:
        return np.zeros((0, 3, 3)), np.zeros((0, 3)), 0
    S, refs = _assignments(X, Y)
    G = np.einsum("qij,kjl->qkil", np.array(quads), S).reshape(-1, 3, 3)
    return G, np.tile(refs, (len(quads), 1)), len(quads)


def on_circle(line: dict, ell: dict | None, cfg: dict) -> bool:
    """True if a merged line is a piece of the detected ellipse: mostly made of ellipse inlier
    segments, or > 80 % of its points within line_on_circle_px (Sampson distance) of it."""
    if ell is None:
        return False
    ids = set(ell["seg_ids"].tolist())
    if sum(s in ids for s in line["segs"]) > 0.5 * len(line["segs"]):
        return True
    p = np.c_[line["pts"], np.ones(len(line["pts"]))]
    grad = 2 * p @ ell["C"]
    d = np.abs(np.einsum("ni,ij,nj->n", p, ell["C"], p)) / np.hypot(grad[:, 0], grad[:, 1])
    return bool((d <= cfg.get("line_on_circle_px", 4.0)).mean() > 0.8)


# ----------------------------------------------------------------------------- main
def estimate_homography(segs: np.ndarray, edges: np.ndarray, mask: np.ndarray, cfg: dict,
                        template: PitchTemplate | None = None) -> dict:
    """Full M1 part 2 on one image (all coordinates at processing resolution).
    Returns a dict with H (image px -> pitch m, or None on failure), H_best (the best
    homography even if its score is below min_score), score, status and intermediate
    results for visualisation."""
    template = template or PitchTemplate()
    h, w = edges.shape[:2]
    out = {"H": None, "H_best": None, "score": 0.0, "status": "", "lines": [], "ellipse": None, "kind": "",
           "n_hypotheses": 0, "n_plausible": 0}
    segs = np.asarray(segs, float).reshape(-1, 4)
    lines = merge_segments(segs, cfg["merge_angle_deg"], cfg["merge_dist_px"], cfg["min_line_length_px"])
    out["lines"] = lines
    X, Y = axis_values(template)

    # centre circle: detect, then drop line candidates that are pieces of the ellipse
    ccfg = cfg.get("circle", {})
    ell = detect_ellipse(segs, (w, h), ccfg, mask) if ccfg.get("enabled", False) else None
    out["ellipse"] = ell
    for l in lines:
        l["on_circle"] = on_circle(l, ell, ccfg)
    cand = [l for l in lines if not l["on_circle"]][: cfg["max_lines"]]
    out["candidates"] = cand

    none = (np.zeros((0, 3, 3)), np.zeros((0, 3)), 0)
    G_l, refs_l, _ = line_hypotheses(cand, X, Y, (w, h), cfg) if len(cand) >= 4 else none
    G_c, refs_c, _ = circle_hypotheses(ell, cand, template, (w, h), ccfg) if ell is not None else none
    G_all, refs = np.concatenate([G_l, G_c]), np.concatenate([refs_l, refs_c])
    kind = np.array(["lines"] * len(G_l) + ["circle"] * len(G_c))
    out["n_hypotheses"] = len(G_all)
    if not len(G_all):
        out["status"] = f"no hypothesis ({len(cand)} lines, {'an' if ell is not None else 'no'} ellipse)"
        return out

    # camera prior: drop hypotheses with an implausible camera before scoring (also the main speed-up)
    pcfg = cfg.get("camera_prior", {})
    if pcfg.get("enabled", False):
        keep = plausible_camera(G_all, (w, h), refs, pcfg)
        G_all, refs, kind = G_all[keep], refs[keep], kind[keep]
    out["n_plausible"] = len(G_all)
    if not len(G_all):
        out["status"] = "no plausible camera"
        return out

    # Evidence for scoring: the Hough segments (straight, long structures) rather than all Canny
    # edges - players produce dense edge clutter that rewards squeezed, wrong hypotheses.
    if cfg.get("score_on", "segments") == "segments":
        evidence = np.zeros((h, w), np.uint8)
        for x1, y1, x2, y2 in np.round(segs).astype(int):
            cv2.line(evidence, (x1, y1), (x2, y2), 255, 1)
    else:
        evidence = edges
    dist = cv2.distanceTransform((evidence == 0).astype(np.uint8), cv2.DIST_L2, 3)
    out["evidence"] = evidence
    ys_, xs_ = np.nonzero((evidence > 0) & (mask > 0))
    if len(xs_) == 0:
        out["status"] = "no line evidence"
        return out
    sel = np.random.default_rng(0).choice(len(xs_), size=min(len(xs_), cfg.get("evidence_points", 300)), replace=False)
    ctx = {"dist": dist, "mask": mask, "samples": template.sample_points(cfg["sample_step_m"]), "tol_px": cfg["match_tol_px"],
           "penalty": cfg["unmatched_penalty"], "ev": np.c_[xs_[sel], ys_[sel]].astype(float), "X": X, "Y": Y,
           "circles": [(a.center[0], a.center[1], a.radius) for a in template.arcs],
           "tol_m": cfg.get("explain_tol_m", 1.0), "tol_px_back": cfg.get("explain_tol_px")}
    scores = score_hypotheses(G_all, refs, ctx)
    if cfg.get("debug"):
        out["G_all"], out["scores"], out["kinds"] = G_all, scores, kind

    # refinement of the top-N hypotheses, then re-ranking: a correct hypothesis gains a lot
    # when all detected lines are fitted to it, a wrong one does not
    axis = template_axis_lines(template)
    elem_of = {}
    for name, (a, v) in axis.items():
        elem_of.setdefault((a, round(v, 6)), next(e for e in template.segments if e.name == name))
    circle_elem = next(a for a in template.arcs if a.name == "centre_circle")
    for l in cand:                                     # extreme points of each merged line
        d = np.array([l["line"][1], -l["line"][0]])
        t = l["pts"] @ d
        l["ends"] = l["pts"][[int(np.argmin(t)), int(np.argmax(t))]]
    m = cfg.get("intersection_margin", 0.5)

    def usable(H):
        """Finite, invertible (least squares from a start with too few constraints can
        collapse to a singular H) and, with the prior on, a plausible camera."""
        if not np.all(np.isfinite(H)) or np.linalg.cond(H) > 1e14:
            return False
        if not pcfg.get("enabled", False):
            return True
        ref = np.c_[cv2.perspectiveTransform(np.array([[[w / 2, h - 1]]], np.float64), H)[0], 1.0]
        return bool(plausible_camera(np.linalg.inv(H)[None], (w, h), ref, pcfg)[0])

    # template axis lines (x = v or y = v) as homogeneous pitch lines
    tlines = [("x", v, np.array([1.0, 0.0, -v])) for v in X] + [("y", v, np.array([0.0, 1.0, -v])) for v in Y]
    T_pitch = np.array([t[2] for t in tlines]).T                    # (3, n_template_lines)
    ends_h = np.array([np.c_[l["ends"], np.ones(2)] for l in cand]).reshape(-1, 2, 3)
    # painted extent of each template line along its direction (e.g. y = 24.84 is painted only
    # for x in [0, 5.5] and [99.5, 105] - its infinite line is also tangent to the centre circle)
    extents = {}
    for name, (a, v) in axis.items():
        e = next(s for s in template.segments if s.name == name)
        lo, hi = sorted((e.p1[1], e.p2[1]) if a == "x" else (e.p1[0], e.p2[0]))
        extents.setdefault((a, round(v, 6)), []).append((lo, hi))
    ext_m = cfg.get("label_extent_margin_m", 3.0)

    def refine(H0):
        # label each detected line with the template line whose image (l_img = H0^T l_pitch) is
        # closest to both of its end points - in pixels, so that far lines are not over-penalised
        labeled, groups = [], []
        Li = H0.T @ T_pitch
        Li = Li / np.hypot(Li[0], Li[1])
        d = np.abs(np.einsum("ckj,jt->ckt", ends_h, Li)).max(1)      # (n_cand, n_template_lines)
        for ci, l in enumerate(cand):
            pe = cv2.perspectiveTransform(l["ends"].reshape(-1, 1, 2), H0).reshape(-1, 2)
            for k in np.argsort(d[ci]):
                if d[ci, k] > cfg["label_tol_px"]:
                    break
                a, v, _ = tlines[k]
                t0, t1 = sorted(pe[:, 1] if a == "x" else pe[:, 0])  # extent of the detected line on the pitch
                if any(t1 >= lo - ext_m and t0 <= hi + ext_m for lo, hi in extents[(a, round(v, 6))]):
                    labeled.append((l["line"], a, v))
                    groups.append((l["pts"], elem_of[(a, round(v, 6))]))
                    break
        n_constraints = 2 * len(groups)                # a line fixes 2 degrees of freedom, a circle 5
        if ell is not None:                            # the ellipse, if H0 maps it onto the centre circle
            pc = cv2.perspectiveTransform(ell["points"].reshape(-1, 1, 2), H0).reshape(-1, 2)
            if np.median(np.abs(np.hypot(*(pc - circle_elem.center).T) - circle_elem.radius)) <= cfg["label_tol_m"]:
                groups.append((ell["points"], circle_elem))
                n_constraints += 5
        best_h = (H0, score_homography(H0, ctx))
        log = [("start", H0, best_h[1])]
        cands = []
        H_r, _ = homography_from_labeled_lines(labeled, (w, h), m, cfg["ransac_m"])
        if H_r is not None:
            cands += [("lines", H_r), ("lines+lsq", refine_homography(H_r, groups)[0])]
        elif n_constraints >= 8:                       # H has 8 degrees of freedom
            cands.append(("lsq", refine_homography(H0, groups)[0]))
        for name, c in cands:
            if not usable(c):
                log.append((name + " (rejected)", c, np.nan))
                continue
            s = score_homography(c, ctx)
            log.append((name, c, s))
            if s > best_h[1]:
                best_h = (c, s)
        return best_h[0], best_h[1], len(labeled), [lab[1:] for lab in labeled], log

    top = np.argsort(-scores)[: cfg.get("refine_top_n", 10)]
    results = [refine(np.linalg.inv(G_all[i])) + (kind[i],) for i in top]
    if cfg.get("debug"):
        out["refine_log"] = [(int(i), r[3], r[4]) for i, r in zip(top, results)]
    H, best_score, n_lab, _, _, best_kind = max(results, key=lambda r: r[1])
    out.update(n_labeled_lines=n_lab, score=best_score, kind=str(best_kind), H_best=H / H[2, 2])
    if best_score < cfg["min_score"]:
        out["status"] = f"low score ({best_score:.0f})"
        return out
    out["H"] = out["H_best"]
    out["status"] = "ok"
    return out

"""M1 - classical pitch calibration, part 2: from Hough segments to a homography.

1. merge_segments     Hough segments -> pitch-line candidates. Canny gives two parallel
                      edges per painted line and Hough splits lines at occlusions, so
                      collinear segments are merged and a line is re-fitted to them.
2. families           lines run along the pitch length ("y-lines": touchlines, box sides) or
                      across it ("x-lines": goal lines, halfway line, box fronts). They are NOT
                      separated by image angle - near a goal both kinds look almost horizontal -
                      but by geometry: pitch-parallel lines meet at a vanishing point far outside
                      the image, while an along-line and an across-line cross inside it.
3. hypotheses         pick 2 + 2 lines that satisfy this and assign them to 2 template y-values
                      and 2 template x-values (respecting the image order). The 4 intersections
                      give a homography for each assignment.
4. score              project the whole template with each hypothesis and count template
                      points that land on an edge pixel (distance transform), minus a penalty
                      for template points that land on grass without an edge.
5. refine             label every detected line with the best hypothesis, re-estimate H
                      from all labelled-line intersections (RANSAC) and refine it with all
                      points of the labelled lines (least squares, metres).
"""
from __future__ import annotations

import itertools

import cv2
import numpy as np

from ..pitch.template import PitchTemplate
from .homography import (axis_values, fit_line, homography_from_labeled_lines, intersect, refine_homography,
                         template_axis_lines)


# ----------------------------------------------------------------------------- lines
def merge_segments(segs: np.ndarray, angle_tol_deg: float, dist_tol_px: float, min_length_px: float) -> list[dict]:
    """Greedy clustering of collinear segments (longest first). Returns lines as dicts with
    the homogeneous line, its angle in [0, 180) degrees, total segment length and points."""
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
                c["line"] = fit_line(c["pts"])
                c["angle"] = np.degrees(np.arctan2(c["line"][0], -c["line"][1])) % 180.0
                break
        else:
            clusters.append({"pts": pts, "length": lengths[i], "line": fit_line(pts), "angle": theta})
    return sorted([c for c in clusters if c["length"] >= min_length_px], key=lambda c: -c["length"])


# ----------------------------------------------------------------------------- scoring
def _count_unique(cells: np.ndarray) -> np.ndarray:
    """Number of distinct non-negative ids per row."""
    s = np.sort(cells, axis=1)
    new = np.c_[s[:, :1] >= 0, (s[:, 1:] != s[:, :-1]) & (s[:, 1:] >= 0)]
    return new.sum(1)


def _score_hypotheses(G: np.ndarray, refs: np.ndarray, samples: np.ndarray, dist: np.ndarray,
                      mask: np.ndarray, tol_px: float, penalty: float, cell_px: int = 3) -> np.ndarray:
    """Vectorised score of pitch->image homographies G (n, 3, 3).

    Counts *distinct image cells* (cell_px x cell_px) rather than template points: a
    degenerate homography that squeezes the whole template onto one image line would
    otherwise put hundreds of template points on the same few edge pixels."""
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


def _explained(H_img2pitch: np.ndarray, ev_pts: np.ndarray, ref_img: np.ndarray, X, Y, circles, tol_m: float):
    """Backward term: share of evidence pixels that a hypothesis explains, i.e. that map
    (image -> pitch) to within tol_m of a template line (infinite x/y lines) or circle."""
    P = np.c_[ev_pts, np.ones(len(ev_pts))].T
    pr = H_img2pitch @ P                                               # (n, 3, E)
    w_ref = np.einsum("nij,j->ni", H_img2pitch, ref_img)[:, 2:3]
    valid = pr[:, 2] * np.sign(w_ref) > 1e-9
    with np.errstate(divide="ignore", invalid="ignore"):
        x, y = pr[:, 0] / pr[:, 2], pr[:, 1] / pr[:, 2]
    d = np.minimum(np.min(np.abs(x[..., None] - np.asarray(X)), -1), np.min(np.abs(y[..., None] - np.asarray(Y)), -1))
    for (cx, cy, r) in circles:
        d = np.minimum(d, np.abs(np.hypot(x - cx, y - cy) - r))
    inside_pitch = (x > -3) & (x < 108) & (y > -3) & (y < 71)
    return (valid & inside_pitch & (np.nan_to_num(d, nan=1e9) <= tol_m)).mean(1)


def _combined(n_m, n_un, explained, penalty):
    """F1 of forward precision (projected template lies on evidence) and backward recall
    (evidence is explained by the template), in [0, 100]."""
    fwd = n_m / np.maximum(n_m + penalty * n_un, 1)
    return 100 * 2 * fwd * explained / np.maximum(fwd + explained, 1e-9)


def score_homography(H_img2pitch: np.ndarray, ctx: dict) -> float:
    G = np.linalg.inv(H_img2pitch)[None]
    h, w = ctx["dist"].shape
    ref_pitch = np.c_[cv2.perspectiveTransform(np.array([[[w / 2, h - 1]]], np.float64), H_img2pitch)[0], 1.0]
    n_m, n_un = _score_hypotheses(G, ref_pitch, ctx["samples"], ctx["dist"], ctx["mask"], ctx["tol_px"], ctx["penalty"])
    ex = _explained(H_img2pitch[None], ctx["ev"], np.array([w / 2, h - 1, 1.0]), ctx["X"], ctx["Y"], ctx["circles"], ctx["tol_m"])
    return float(_combined(n_m, n_un, ex, ctx["penalty"])[0])


# ----------------------------------------------------------------------------- main
def estimate_homography(segs: np.ndarray, edges: np.ndarray, mask: np.ndarray, cfg: dict,
                        template: PitchTemplate | None = None) -> dict:
    """Full M1 part 2 on one image (all coordinates at processing resolution).
    Returns a dict with H (image px -> pitch m, or None on failure), score, status and
    intermediate results for visualisation."""
    template = template or PitchTemplate()
    h, w = edges.shape[:2]
    out = {"H": None, "score": 0.0, "status": "", "lines": []}
    lines = merge_segments(segs, cfg["merge_angle_deg"], cfg["merge_dist_px"], cfg["min_line_length_px"])
    out["lines"] = lines
    cand = lines[: cfg["max_lines"]]
    if len(cand) < 4:
        out["status"] = f"too few lines ({len(cand)})"
        return out
    X, Y = axis_values(template)
    # Evidence for scoring: the Hough segments (straight, long structures) rather than all Canny
    # edges - players produce dense edge clutter that rewards squeezed, wrong hypotheses.
    if cfg.get("score_on", "segments") == "segments":
        evidence = np.zeros((h, w), np.uint8)
        for x1, y1, x2, y2 in np.round(np.asarray(segs).reshape(-1, 4)).astype(int):
            cv2.line(evidence, (x1, y1), (x2, y2), 255, 1)
    else:
        evidence = edges
    dist = cv2.distanceTransform((evidence == 0).astype(np.uint8), cv2.DIST_L2, 3)
    out["evidence"] = evidence
    samples = template.sample_points(cfg["sample_step_m"])
    ys_, xs_ = np.nonzero((evidence > 0) & (mask > 0))
    if len(xs_) == 0:
        out["status"] = "no line evidence"
        return out
    sel = np.random.default_rng(0).choice(len(xs_), size=min(len(xs_), cfg.get("evidence_points", 300)), replace=False)
    ctx = {"dist": dist, "mask": mask, "samples": samples, "tol_px": cfg["match_tol_px"],
           "penalty": cfg["unmatched_penalty"], "ev": np.c_[xs_[sel], ys_[sel]].astype(float), "X": X, "Y": Y,
           "circles": [(a.center[0], a.center[1], a.radius) for a in template.arcs],
           "tol_m": cfg.get("explain_tol_m", 1.0)}
    m = cfg.get("intersection_margin", 0.5)
    center, diag = np.array([w / 2, h / 2]), float(np.hypot(w, h))

    def near_image(p):
        return p is not None and -m * w <= p[0] <= (1 + m) * w and -m * h <= p[1] <= (1 + m) * h

    def same_family(l1, l2):
        # pitch-parallel lines meet at a vanishing point far outside the image (or never)
        p = intersect(l1["line"], l2["line"])
        return p is None or np.linalg.norm(p - center) > cfg["vanishing_min_dist"] * diag

    # Families are not split by image angle: near a goal, lines across the pitch look almost
    # horizontal too. Instead, any 2 + 2 lines are tried; the two "along" lines must not meet
    # inside the image, likewise the two "across" lines, and every along/across pair must.
    G_list, refs = [], []
    n_combos = 0
    for ia, ib in itertools.combinations(range(len(cand)), 2):
        a1, a2 = cand[ia], cand[ib]
        if not same_family(a1, a2):
            continue
        rest = [k for k in range(len(cand)) if k not in (ia, ib)]
        for ic, id_ in itertools.combinations(rest, 2):
            b1, b2 = cand[ic], cand[id_]
            if not same_family(b1, b2):
                continue
            q = {(i, j): intersect(ya["line"], xb["line"]) for i, ya in enumerate((a1, a2)) for j, xb in enumerate((b1, b2))}
            if not all(near_image(p) for p in q.values()):
                continue
            # image order from the intersections: "along" lines top -> bottom (pitch y up),
            # "across" lines left -> right (pitch x up)
            ya_order = sorted((0, 1), key=lambda i: q[(i, 0)][1] + q[(i, 1)][1])
            xb_order = sorted((0, 1), key=lambda j: q[(0, j)][0] + q[(1, j)][0])
            (i1, i2), (j1, j2) = ya_order, xb_order
            img4 = np.array([q[(i1, j1)], q[(i1, j2)], q[(i2, j1)], q[(i2, j2)]], np.float32)
            n_combos += 1
            for (y1, y2) in itertools.combinations(Y, 2):
                for (x1, x2) in itertools.combinations(X, 2):
                    pitch4 = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]], np.float32)
                    G_list.append(cv2.getPerspectiveTransform(pitch4, img4))
                    refs.append([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
    if not G_list:
        out["status"] = "no valid line intersections"
        return out
    G_all, refs = np.array(G_list), np.array(refs)
    scores, ref_img = [], np.array([w / 2, h - 1, 1.0])     # bottom-centre pixel always shows grass
    for i in range(0, len(G_all), 2048):
        Gc = G_all[i:i + 2048]
        n_m, n_un = _score_hypotheses(Gc, refs[i:i + 2048], samples, dist, mask, ctx["tol_px"], ctx["penalty"])
        ex = _explained(np.linalg.inv(Gc), ctx["ev"], ref_img, X, Y, ctx["circles"], ctx["tol_m"])
        scores.append(_combined(n_m, n_un, ex, ctx["penalty"]))
    scores = np.concatenate(scores)
    out["n_hypotheses"] = len(G_all)
    if cfg.get("debug"):
        out["G_all"], out["scores"] = G_all, scores

    # refinement of the top-N hypotheses, then re-ranking: a correct hypothesis gains a lot
    # when all detected lines are fitted to it, a wrong one does not
    axis = template_axis_lines(template)
    elem_of = {}
    for name, (a, v) in axis.items():
        elem_of.setdefault((a, round(v, 6)), next(e for e in template.segments if e.name == name))
    for l in lines:                                    # extreme points of each merged line
        d = np.array([l["line"][1], -l["line"][0]])
        t = l["pts"] @ d
        l["ends"] = l["pts"][[int(np.argmin(t)), int(np.argmax(t))]]

    def refine(H0):
        labeled, groups = [], []
        for l in lines:
            p = cv2.perspectiveTransform(l["ends"].reshape(-1, 1, 2), H0).reshape(-1, 2)
            for a, vals, coord in (("x", X, 0), ("y", Y, 1)):
                dv = [max(abs(p[0, coord] - v), abs(p[1, coord] - v)) for v in vals]
                k = int(np.argmin(dv))
                if dv[k] <= cfg["label_tol_m"]:
                    labeled.append((l["line"], a, vals[k]))
                    groups.append((l["pts"], elem_of[(a, round(vals[k], 6))]))
                    break
        best_h = (H0, score_homography(H0, ctx))
        H_r, _ = homography_from_labeled_lines(labeled, (w, h), m, cfg["ransac_m"])
        if H_r is not None:
            cands = [H_r, refine_homography(H_r, groups)[0]]
            for c in cands:
                s = score_homography(c, ctx)
                if s > best_h[1]:
                    best_h = (c, s)
        return best_h[0], best_h[1], len(labeled)

    top = np.argsort(-scores)[: cfg.get("refine_top_n", 10)]
    results = [refine(np.linalg.inv(G_all[i])) for i in top]
    H, best_score, n_lab = max(results, key=lambda r: r[1])
    out["n_labeled_lines"] = n_lab
    out["score"] = best_score
    if best_score < cfg["min_score"]:
        out["status"] = f"low score ({best_score:.0f})"
        return out
    out["H"] = H / H[2, 2]
    out["status"] = "ok"
    return out

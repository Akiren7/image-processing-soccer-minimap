"""Tests for M1 part 2: camera prior, centre-circle ellipse + hypotheses, line hypotheses."""
import numpy as np

from soccer_minimap.calibration.centre_circle import circle_hypotheses, detect_ellipse, intersect_line_conic
from soccer_minimap.calibration.homography import (axis_values, camera_from_homographies, fit_line,
                                                    plausible_camera)
from soccer_minimap.calibration.line_matching import line_hypotheses, merge_segments
from soccer_minimap.geometry import apply_homography
from soccer_minimap.pitch import PitchTemplate

TPL = PitchTemplate()
W_IMG, H_IMG = 1280, 720
PRIOR = {"min_height_m": 3.0, "max_height_m": 50.0, "min_y_m": 50.0, "x_range_m": [-50.0, 155.0]}
CIRCLE_CFG = {"ransac_iters": 1500, "tol_px": 2.0, "mid_tol_px": 6.0, "min_segments": 4,
              "min_axis_frac": 0.08, "max_axis_frac": 0.6, "min_ratio": 0.08, "max_ratio": 0.9, "max_tilt_deg": 35,
              "min_coverage": 0.5, "min_cross_angle_deg": 30, "max_centre_offset": 0.35,
              "centre_t_range": [0.25, 0.5], "centre_samples": 11}


def broadcast_G(cam=(52.5, 100.0, -15.0), look_at=(52.5, 34.0, 0.0), f=1400.0):
    """Pitch (m) -> image (px) homography of a pinhole camera (pitch axes: z = x cross y,
    so the camera above the pitch has z < 0)."""
    C, T = np.array(cam, float), np.array(look_at, float)
    zc = (T - C) / np.linalg.norm(T - C)                 # optical axis
    xc = np.cross(zc, [0, 0, -1.0])                      # image x: horizontal
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)                                # image y: down
    R = np.stack([xc, yc, zc])                           # world -> camera rows
    K = np.array([[f, 0, W_IMG / 2], [0, f, H_IMG / 2], [0, 0, 1.0]])
    t = -R @ C
    return K @ np.c_[R[:, 0], R[:, 1], t]


def test_camera_from_homography_recovers_focal_and_centre():
    G = broadcast_G(cam=(40.0, 95.0, -12.0), look_at=(30.0, 30.0, 0.0), f=1700.0)
    f, C = camera_from_homographies(G * -3.0, (W_IMG, H_IMG), np.array([30.0, 30.0, 1.0]))   # scale/sign free
    assert abs(f - 1700.0) < 1.0
    np.testing.assert_allclose(C, [40.0, 95.0, -12.0], atol=0.05)
    assert plausible_camera(G[None], (W_IMG, H_IMG), np.array([[30.0, 30.0, 1.0]]), PRIOR)[0]
    # the same image explained by a camera on the far side of the pitch is rejected
    flip = np.array([[-1, 0, 105.0], [0, -1, 68.0], [0, 0, 1]])        # 180 degree pitch rotation
    assert not plausible_camera((G @ flip)[None], (W_IMG, H_IMG), np.array([[75.0, 38.0, 1.0]]), PRIOR)[0]


def _segments_from_polyline(pts, piece_px=30.0):
    """Split an image polyline into short straight segments, like a Hough transform would."""
    segs, acc = [], [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p - acc[0]) >= piece_px:
            segs.append([*acc[0], *p])
            acc = [p]
    return np.array(segs, float)


def test_centre_circle_detection_and_hypothesis():
    G = broadcast_G()
    circ = next(a for a in TPL.arcs if a.name == "centre_circle")
    ell_img = apply_homography(G, circ.sample(0.2))
    half = apply_homography(G, np.array([[52.5, y] for y in np.linspace(0, 68, 50)]))
    touch = apply_homography(G, np.array([[x, 0.0] for x in np.linspace(20, 85, 50)]))
    segs = np.vstack([_segments_from_polyline(ell_img), [[*half[0], *half[-1]]], [[*touch[0], *touch[-1]]]])
    ell = detect_ellipse(segs, (W_IMG, H_IMG), CIRCLE_CFG)
    # 30 px chords deviate > tol_px from the ellipse at its sharp ends -> not full coverage
    assert ell is not None and ell["coverage"] > 0.7
    # the detected conic passes through the projected circle
    p = np.c_[ell_img, np.ones(len(ell_img))]
    alg = np.abs(np.einsum("ni,ij,nj->n", p, ell["C"], p)) / np.abs(ell["C"]).max()
    assert np.median(alg) < 1e-3
    lines = [{"line": fit_line(half)}, {"line": fit_line(touch)}]
    assert len(intersect_line_conic(lines[0]["line"], ell["C"])) == 2
    Gs, refs, which = circle_hypotheses(ell, lines, TPL, (W_IMG, H_IMG), CIRCLE_CFG)
    assert len(Gs) > 0 and np.all(which == 0)
    grid = np.array([(x, y) for x in np.arange(35, 71, 5.0) for y in np.arange(10, 60, 5.0)])
    truth = apply_homography(G, grid)
    errs = [np.nanmean(np.linalg.norm(apply_homography(Gi, grid) - truth, axis=1)) for Gi in Gs]
    assert min(errs) < 2.0          # the touchline-fixed hypothesis is (nearly) exact (pixels)


def test_line_hypotheses_contain_the_truth():
    G = broadcast_G(cam=(30.0, 90.0, -14.0), look_at=(12.0, 34.0, 0.0), f=1500.0)
    names = ["L_penalty_area_front", "goal_line_L", "L_penalty_area_side_T", "L_penalty_area_side_B", "touchline_T"]
    elems = {e.name: e for e in TPL.segments}
    lines = []
    for n in names:
        img = apply_homography(G, elems[n].sample(0.5))
        lines.append({"line": fit_line(img), "length": 500.0})
    X, Y = axis_values(TPL)
    cfg = {"intersection_margin": 0.5, "vanishing_min_dist": 0.4}
    Gs, refs, n_quads = line_hypotheses(lines, X, Y, (W_IMG, H_IMG), cfg)
    assert n_quads > 0
    pts = np.array([[5.0, 20.0], [15.0, 50.0], [10.0, 34.0]])
    truth = apply_homography(G, pts)
    errs = np.array([np.max(np.linalg.norm(apply_homography(Gi, pts) - truth, axis=1)) for Gi in Gs])
    assert errs.min() < 0.5
    # and the camera prior keeps it
    best = int(np.argmin(errs))
    assert plausible_camera(Gs[best:best + 1], (W_IMG, H_IMG), refs[best:best + 1], PRIOR)[0]


def _synthetic_view(G):
    """Hough-like segments of all template elements visible through pitch->image G."""
    import cv2
    segs = []
    for e in TPL.elements:
        img = apply_homography(G, e.sample(0.25))
        ok = np.isfinite(img).all(1) & (img[:, 0] >= 0) & (img[:, 0] < W_IMG) & (img[:, 1] >= 0) & (img[:, 1] < H_IMG)
        if ok.sum() >= 2:
            segs.append(_segments_from_polyline(img[ok], 40.0))
    segs = np.vstack([s for s in segs if len(s)])
    edges = np.zeros((H_IMG, W_IMG), np.uint8)
    for x1, y1, x2, y2 in np.round(segs).astype(int):
        cv2.line(edges, (x1, y1), (x2, y2), 255, 1)
    return segs, edges


def test_estimate_homography_end_to_end_on_synthetic_views():
    from soccer_minimap.calibration.line_matching import estimate_homography
    from soccer_minimap.config import load_config
    from soccer_minimap.eval.calibration_metrics import grid_error
    cfg = load_config("calibration")["m1"]["matching"]
    mask = np.full((H_IMG, W_IMG), 255, np.uint8)
    # cameras like the SN-GSR main camera (implied by the reference homographies: ~10-15 m high,
    # 20-30 m behind the near touchline, f ~ 1700-2500 px at 1280 px width)
    views = {"left penalty area": broadcast_G(cam=(55.0, 90.0, -12.0), look_at=(12.0, 34.0, 0.0), f=2000.0),
             "midfield (circle)": broadcast_G(cam=(52.5, 90.0, -12.0), look_at=(52.5, 30.0, 0.0), f=1700.0),
             "right penalty area": broadcast_G(cam=(55.0, 95.0, -14.0), look_at=(88.0, 30.0, 0.0), f=2200.0)}
    for name, G in views.items():
        segs, edges = _synthetic_view(G)
        res = estimate_homography(segs, edges, mask, cfg, TPL)
        assert res["H"] is not None, name
        assert grid_error(res["H"], np.linalg.inv(G), W_IMG, H_IMG) < 0.5, name


def test_calibration_metrics():
    import pandas as pd

    from soccer_minimap.eval.calibration_metrics import grid_error, summarize
    G = broadcast_G()
    H = np.linalg.inv(G)
    assert grid_error(H, H, W_IMG, H_IMG) < 1e-9
    assert np.isnan(grid_error(None, H, W_IMG, H_IMG))
    df = pd.DataFrame({"clip": ["a", "a", "b"], "score": [80, 20, 60], "grid_err_m": [0.5, 9.0, 3.0],
                       "player_err_m": [0.5, 9.0, 3.0], "ref_player_err_m": [0.4, 0.4, 0.4],
                       "has_ref": [True, True, True], "ms": [1, 1, 1]})
    s = summarize(df, 50)
    assert s.loc["a", "completeness"] == 0.5 and s.loc["a", "success_2m"] == 0.5
    assert s.loc["b", "wrong_5m_of_accepted"] == 0.0 and s.loc["b", "success_2m"] == 0.0


def test_merge_segments_keeps_member_ids():
    segs = np.array([[0, 100, 200, 100], [210, 100, 400, 101], [0, 300, 50, 200]], float)
    lines = merge_segments(segs, 2.0, 6, 60)
    assert sorted(lines[0]["segs"]) == [0, 1]

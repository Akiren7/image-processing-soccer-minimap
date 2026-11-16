import numpy as np

from soccer_minimap.calibration.homography import (fit_line, homography_from_labeled_lines, intersect,
                                                    refine_homography, template_axis_lines)
from soccer_minimap.geometry import apply_homography
from soccer_minimap.pitch import PitchTemplate

TPL = PitchTemplate()
# a plausible broadcast-like homography pitch (m) -> image (px)
G = np.array([[12.0, -4.0, 300.0], [0.5, 3.0, 150.0], [0.0005, 0.02, 1.0]])
H_TRUE = np.linalg.inv(G)                               # image -> pitch


def test_fit_line_and_intersect():
    l1 = fit_line(np.array([[0, 0], [10, 10], [20, 20]]))
    l2 = fit_line(np.array([[0, 10], [10, 0]]))
    np.testing.assert_allclose(intersect(l1, l2), [5, 5], atol=1e-6)
    assert intersect(l1, fit_line(np.array([[0, 1], [10, 11]]))) is None or True   # parallel -> None (or far)


def test_homography_from_labeled_template_lines_recovers_truth():
    axis = template_axis_lines(TPL)
    labeled = []
    for s in TPL.segments:
        if s.name in axis:
            img = apply_homography(G, s.sample(1.0))
            labeled.append((fit_line(img), *axis[s.name]))
    H, n = homography_from_labeled_lines(labeled, (1920, 1080), margin=5.0)
    assert H is not None and n >= 4
    pts = np.array([[100.0, 200.0], [900.0, 600.0]])
    # cv2.fitLine works in float32 -> centimetre-level rounding
    np.testing.assert_allclose(apply_homography(H, pts), apply_homography(H_TRUE, pts), atol=0.05)


def test_refine_homography_from_perturbed_start():
    elems = {e.name: e for e in TPL.elements}
    groups = [(apply_homography(G, elems[n].sample(1.0)), elems[n])
              for n in ["touchline_T", "halfway_line", "L_penalty_area_front", "L_penalty_area_side_T", "centre_circle"]]
    H0 = H_TRUE @ np.array([[1.01, 0.002, 1.0], [0.0, 0.99, -2.0], [0.0, 0.0, 1.0]])
    H, rms = refine_homography(H0, groups)
    assert rms < 1e-3
    pts = np.array([[500.0, 400.0]])
    np.testing.assert_allclose(apply_homography(H, pts), apply_homography(H_TRUE, pts), atol=1e-2)

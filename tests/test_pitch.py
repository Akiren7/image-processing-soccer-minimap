import numpy as np
import pytest

from soccer_minimap.config import load_config
from soccer_minimap.geometry import apply_homography
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate, ROBOFLOW_32_TO_OURS, roboflow_to_our_ids
from soccer_minimap.pitch.roboflow import roboflow_vertices_m


@pytest.fixture(scope="module")
def tpl():
    return PitchTemplate.from_config(load_config("pitch"))


def test_keypoints_unique_and_inside(tpl):
    kps = tpl.keypoint_array()
    assert len(tpl.keypoints) == 39
    assert [k.id for k in tpl.keypoints] == list(range(39))
    assert len({k.name for k in tpl.keypoints}) == 39
    assert len({(round(x, 6), round(y, 6)) for x, y in kps}) == 39
    assert kps[:, 0].min() >= 0 and kps[:, 0].max() <= 105
    assert kps[:, 1].min() >= 0 and kps[:, 1].max() <= 68


def test_known_coordinates(tpl):
    kp = {k.name: k.xy for k in tpl.keypoints}
    assert kp["L_PA_FRONT_T"] == pytest.approx((16.5, 13.84))
    assert kp["L_GA_FRONT_B"] == pytest.approx((5.5, 43.16))
    assert kp["R_PENALTY_SPOT"] == pytest.approx((94.0, 34.0))
    assert kp["C_CIRCLE_T"] == pytest.approx((52.5, 24.85))
    assert kp["L_PA_ARC_T"] == pytest.approx((16.5, 34 - np.sqrt(9.15**2 - 5.5**2)))


@pytest.mark.parametrize("kind,min_elems", [("intersection", 2), ("on_line", 1), ("tangent", 1)])
def test_keypoints_lie_on_painted_elements(tpl, kind, min_elems):
    for k in tpl.keypoints:
        if k.kind == kind:
            through = tpl.elements_through(k.xy, tol=1e-6)
            assert len(through) >= min_elems, (k.name, through)
            if kind != "intersection":
                assert len(through) < 2 or k.name.startswith("C_CIRCLE"), (k.name, through)


def test_flip_index_is_mirror(tpl):
    fi = tpl.flip_index()
    kps = tpl.keypoint_array()
    assert sorted(fi) == list(range(len(fi)))
    assert [fi[j] for j in fi] == list(range(len(fi)))  # involution
    mirrored = np.c_[105 - kps[:, 0], kps[:, 1]]
    np.testing.assert_allclose(kps[fi], mirrored, atol=1e-9)


def test_roboflow_mapping_preserves_layout(tpl):
    ids = roboflow_to_our_ids(tpl)
    assert len(ids) == 32 and len(set(ids)) == 32 and len(ROBOFLOW_32_TO_OURS) == 32
    ours = tpl.keypoint_array()[ids]
    theirs = roboflow_vertices_m()
    # Different dimensions, same layout: the rank order of x and of y must match.
    for axis in (0, 1):
        r_ours = np.unique(np.round(ours[:, axis], 4), return_inverse=True)[1]
        r_theirs = np.unique(np.round(theirs[:, axis], 4), return_inverse=True)[1]
        np.testing.assert_array_equal(r_ours, r_theirs)


def test_keypoint_sets_from_config(tpl):
    sets = load_config("calibration")["keypoint_sets"]
    sizes = {name: len(tpl.ids_by_kind(kinds)) for name, kinds in sets.items()}
    assert sizes == {"all": 39, "no_virtual": 35, "strict": 31}
    virtual = {tpl.keypoints[i].name for i in tpl.ids_by_kind(["on_line"])}
    assert virtual == {"L_PA_FRONT_GA_T", "L_PA_FRONT_GA_B", "R_PA_FRONT_GA_T", "R_PA_FRONT_GA_B"}
    with pytest.raises(ValueError):
        tpl.ids_by_kind(["corner"])


def test_homography_roundtrip():
    H = np.array([[0.9, 0.1, 5.0], [-0.05, 1.1, 2.0], [1e-4, 2e-4, 1.0]])
    pts = np.random.default_rng(0).uniform(0, 100, (50, 2))
    back = apply_homography(np.linalg.inv(H), apply_homography(H, pts))
    np.testing.assert_allclose(back, pts, atol=1e-8)


def test_homography_sign_invariance_and_horizon():
    # H and -H are the same homography: identical coordinates and validity.
    H = np.array([[1.0, 0.2, 3.0], [0.1, 1.5, -2.0], [0.0, 0.01, 1.0]])  # horizon at v = -100
    pts = np.array([[10.0, 50.0], [5.0, -150.0]])  # first below, second beyond the horizon
    ref = (0.0, 0.0)
    a, va = apply_homography(H, pts, return_valid=True, ref=ref)
    b, vb = apply_homography(-H, pts, return_valid=True, ref=ref)
    np.testing.assert_array_equal(va, [True, False])
    np.testing.assert_array_equal(va, vb)
    np.testing.assert_allclose(a[0], b[0])


def test_unicode_safe_io(tmp_path):
    from soccer_minimap.io import imread, imwrite
    img = np.random.default_rng(0).integers(0, 255, (20, 30, 3), dtype=np.uint8)
    p = tmp_path / "ŞĞÜİ_çğüöı" / "x.png"
    imwrite(p, img)
    np.testing.assert_array_equal(imread(p), img)


def test_minimap_corners(tpl):
    r = MinimapRenderer.from_config(tpl, load_config("pitch"))
    px = r.to_px(np.array([[0, 0], [105, 68]]))
    np.testing.assert_allclose(px, [[32, 32], [872, 576]])
    img = r.draw_pitch()
    assert img.shape == (r.size[1], r.size[0], 3)

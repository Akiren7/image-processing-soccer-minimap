"""Homography smoothing (H2), coverage-normalised heatmaps and T1 team colours, on synthetic data."""
import cv2
import numpy as np

from soccer_minimap.calibration.smoothing import HomographySmoother, smooth_sequence
from soccer_minimap.eval.calibration_metrics import grid_error
from soccer_minimap.projection.heatmap import HeatmapAccumulator, PitchGrid
from soccer_minimap.teams.hsv_kmeans import colour_feature, fit_teams, map_to_reference, shirt_crop, track_majority

W, HH = 1920, 1080


def H_view(x_shift=0.0):
    """Image -> pitch homography of a camera looking at the left half, panned by x_shift metres."""
    img = np.float32([[300, 300], [1620, 300], [1900, 1000], [20, 1000]])
    pitch = np.float32([[0, 10], [60, 10], [55, 60], [5, 60]]) + np.float32([x_shift, 0])
    return cv2.getPerspectiveTransform(img, pitch).astype(float)


def noisy(H, rng, px=3.0):
    img = np.float32([[300, 300], [1620, 300], [1900, 1000], [20, 1000]])
    pitch = cv2.perspectiveTransform(img[None], H)[0]
    return cv2.getPerspectiveTransform(img, (pitch + rng.normal(0, px * 0.05, pitch.shape)).astype(np.float32)).astype(float)


def test_smoother_reduces_noise_and_holds_failures():
    rng = np.random.default_rng(0)
    truth = [H_view(0.2 * t) for t in range(100)]                  # slow pan
    obs = [noisy(H, rng, px=15) if t % 7 else None for t, H in enumerate(truth)]   # ~0.75 m noise, every 7th fails
    raw, _ = smooth_sequence(obs, (W, HH), "raw")
    ema, st = smooth_sequence(obs, (W, HH), "ema")
    e_raw = np.nanmean([grid_error(h, g, W, HH) for h, g in zip(raw, truth) if h is not None])
    e_ema = np.nanmean([grid_error(h, g, W, HH) for h, g in zip(ema[5:], truth[5:]) if h is not None])
    assert e_ema < e_raw
    assert all(h is not None for h in ema[2:])                     # failures are bridged
    assert "held" in st


def test_smoother_rejects_outlier_and_recovers_from_wrong_start():
    truth = H_view()
    mirrored = cv2.getPerspectiveTransform(np.float32([[300, 300], [1620, 300], [1900, 1000], [20, 1000]]),
                                           np.float32([[105, 58], [45, 58], [50, 8], [100, 8]])).astype(float)
    seq = [mirrored, truth, truth, truth, mirrored, truth, truth]
    out, st = smooth_sequence(seq, (W, HH), "ema")
    assert out[0] is None and st[0] == "tentative"                 # an unconfirmed first frame is not used
    assert grid_error(out[2], truth, W, HH) < 0.1
    assert st[4] == "outlier" and grid_error(out[4], truth, W, HH) < 0.1   # a single wrong frame is ignored
    cut = [truth] * 5 + [mirrored] * 4                             # a real camera change is followed
    out, st = smooth_sequence(cut, (W, HH), "ema")
    assert "reset" in st and grid_error(out[-1], mirrored, W, HH) < 0.1


def test_every_kth_frame_with_hold():
    seq = [H_view(0.1 * t) for t in range(30)]
    out, _ = smooth_sequence(seq, (W, HH), "hold", every=10)
    assert all(h is not None for h in out)
    assert grid_error(out[9], seq[9], W, HH) > grid_error(out[10], seq[10], W, HH)


def test_coverage_normalised_density():
    grid = PitchGrid(1.0)
    acc = HeatmapAccumulator(grid)
    left = np.zeros((grid.ny, grid.nx), bool)
    left[:, :52] = True
    for t in range(100):
        vis = left if t < 90 else ~left                  # the right half is seen only 10 frames
        pts = np.array([[20.0, 30.0]]) if t < 90 else np.array([[80.0, 30.0]])
        acc.add(pts, visible=vis)
    d = acc.density(smooth_sigma_cells=0)
    # one player in both places whenever the camera looked there: same density despite 9x less coverage
    assert abs(d[30, 20] - 1.0) < 1e-9 and abs(d[30, 80] - 1.0) < 1e-9
    assert np.isnan(acc.density(smooth_sigma_cells=0, min_coverage=20)[30, 80])   # too little coverage


def test_t1_separates_two_kits():
    rng = np.random.default_rng(0)
    feats, truth = [], []
    for i in range(60):
        img = np.full((120, 60, 3), (60, 140, 60), np.uint8)            # grass
        kit = (200, 60, 30) if i % 2 else (240, 240, 240)              # blue (BGR) vs white kits
        img[20:60, 15:45] = np.clip(np.array(kit) + rng.normal(0, 8, 3), 0, 255)
        crop = shirt_crop(img, (0, 0, 60, 120))
        feats.append(colour_feature(crop, (30, 40, 20), (90, 255, 255)))
        truth.append("left" if i % 2 else "right")
    km = fit_teams(np.array(feats))
    _, acc = map_to_reference(list(km.predict(np.array(feats))), truth)
    assert acc == 1.0
    assert track_majority([1, 1, 1, 2], [0, 0, 1, 1]) == {1: 0, 2: 1}

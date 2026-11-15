"""Tests for pitch segmentation, line detection, line metrics and the GSR loader."""
import json

import cv2
import numpy as np

from soccer_minimap.calibration import classical_hough as ch
from soccer_minimap.calibration import pitch_mask as pm
from soccer_minimap.datasets.soccernet_gsr import GSRSequence, gsr_to_pitch
from soccer_minimap.eval.line_metrics import line_detection_pr

PM_CFG = {"hsv_low": [30, 40, 20], "hsv_high": [90, 255, 255], "open_ksize": 5, "close_ksize": 25,
          "fill_mode": "holes"}
LINE_CFG = {"tophat_ksize": 15, "mask_erode": 5, "hough_input": "canny", "blur_ksize": 3, "canny_low": 30,
            "canny_high": 90, "hough_rho": 1, "hough_theta_deg": 0.5, "hough_threshold": 40,
            "min_line_length": 40, "max_line_gap": 10}


def synthetic_frame():
    """Grey 'stands' on top, green pitch below with a white line and a dark 'player'."""
    img = np.full((360, 640, 3), (120, 120, 120), np.uint8)
    img[120:] = (40, 140, 40)
    cv2.line(img, (60, 300), (580, 200), (255, 255, 255), 3)
    cv2.rectangle(img, (300, 250), (315, 300), (20, 20, 120), -1)
    return img


def test_pitch_mask_selects_grass_and_fills_player_hole():
    img = synthetic_frame()
    m, steps = pm.pitch_mask(img, PM_CFG, return_steps=True)
    assert m[:110].max() == 0                       # stands excluded
    assert m[140:].min() == 255                     # whole grass area incl. line and player
    assert steps["green"][270, 307] == 0            # player was a hole before filling


def test_detects_the_painted_line_only():
    img = synthetic_frame()
    m = pm.pitch_mask(img, PM_CFG)
    segs = ch.detect_line_segments(img, m, LINE_CFG)
    assert len(segs) >= 1
    gt = {"line": np.array([[60, 300], [580, 200]], float)}
    r = line_detection_pr(segs, gt, img.shape, 1.0, tol_px=5)
    assert r["precision"] > 0.9 and r["recall"] > 0.8


def test_line_metrics_perfect_and_empty():
    gt = {"a": np.array([[0, 10], [99, 10]], float)}
    perfect = line_detection_pr(np.array([[0, 10, 99, 10]], np.float32), gt, (50, 100), 1.0, 3)
    assert perfect["precision"] == 1.0 and perfect["recall"] == 1.0
    empty = line_detection_pr(np.zeros((0, 4), np.float32), gt, (50, 100), 1.0, 3)
    assert empty["precision"] == 0.0 and empty["recall"] == 0.0 and empty["f1"] == 0.0


def test_hough_returns_n_by_4():
    b = np.zeros((100, 200), np.uint8)
    cv2.line(b, (10, 50), (190, 50), 255, 1)
    segs = ch.hough_segments(b, 1, 1, 30, 50, 5)
    assert segs.ndim == 2 and segs.shape[1] == 4


def test_gsr_to_pitch_origin():
    np.testing.assert_allclose(gsr_to_pitch([0, 0]), [52.5, 34.0])
    np.testing.assert_allclose(gsr_to_pitch([[-52.5, -34], [52.5, 34]]), [[0, 0], [105, 68]])


def test_gsr_sequence_parsing(tmp_path):
    seq_dir = tmp_path / "SNGS-999"
    (seq_dir / "img1").mkdir(parents=True)
    cv2.imencode(".jpg", np.zeros((4, 4, 3), np.uint8))[1].tofile(str(seq_dir / "img1" / "000001.jpg"))
    labels = {
        "info": {"name": "SNGS-999", "seq_length": 2},
        "images": [{"image_id": "1", "file_name": "000001.jpg", "width": 1920, "height": 1080},
                   {"image_id": "2", "file_name": "000002.jpg", "width": 1920, "height": 1080}],
        "annotations": [
            {"image_id": "1", "supercategory": "object", "track_id": 7, "category_id": 1,
             "attributes": {"role": "player", "team": "left", "jersey": "10"},
             "bbox_image": {"x": 100, "y": 200, "w": 20, "h": 60},
             "bbox_pitch": {"x_bottom_middle": -10.0, "y_bottom_middle": 5.0}},
            {"image_id": "1", "supercategory": "pitch", "category_id": 5,
             "lines": {"Middle line": [{"x": 0.5, "y": 0.0}, {"x": 0.5, "y": 1.0}]}},
        ],
        "categories": [],
    }
    (seq_dir / "Labels-GameState.json").write_text(json.dumps(labels), encoding="utf-8")
    seq = GSRSequence(seq_dir)
    assert len(seq) == 1                                  # frame 2 has no image on disk
    f = seq[0]
    o = f.objects[0]
    np.testing.assert_allclose(o.foot_px, [110, 260])
    np.testing.assert_allclose(o.pitch_xy, [42.5, 39.0])
    np.testing.assert_allclose(f.lines["Middle line"], [[960, 0], [960, 1080]])

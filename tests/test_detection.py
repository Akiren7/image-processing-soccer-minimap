import numpy as np

from soccer_minimap.detection.yolo_detector import Detection, filter_by_mask
from soccer_minimap.eval.detection_metrics import box_iou, match_detections, prf


def test_box_iou():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(box_iou(a, b), [[1.0, 50 / 150, 0.0]])


def test_greedy_matching_prefers_high_scores_and_is_one_to_one():
    gt = [[0, 0, 10, 10]]
    dets = [[1, 0, 11, 10], [0, 0, 10, 10]]          # both overlap the same GT box
    pairs = match_detections(dets, [0.3, 0.9], gt, 0.5)
    assert pairs == [(1, 0)]                          # only the higher-scoring one is a TP


def test_prf():
    assert prf(8, 10, 16) == {"precision": 0.8, "recall": 0.5, "f1": 2 * 0.8 * 0.5 / 1.3}
    assert prf(0, 0, 5)["f1"] == 0.0


def test_foot_point_and_mask_filter():
    on = Detection(np.array([10.0, 10.0, 20.0, 40.0]), 0.9, "person")
    off = Detection(np.array([60.0, 10.0, 70.0, 40.0]), 0.9, "person")
    np.testing.assert_allclose(on.foot_px, [15, 40])
    mask = np.zeros((50, 100), np.uint8)
    mask[:, :50] = 255                                 # pitch on the left half only
    assert filter_by_mask([on, off], mask) == [on]

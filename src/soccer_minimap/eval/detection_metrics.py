"""Detection evaluation: greedy IoU matching, precision / recall / F1."""
from __future__ import annotations

import numpy as np


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (N, 4) and (M, 4) boxes in x1, y1, x2, y2 format."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match_detections(det_boxes, det_scores, gt_boxes, iou_thr: float = 0.5) -> list[tuple[int, int]]:
    """Greedy matching in descending score order (as in PASCAL VOC / COCO).
    Returns (detection index, ground-truth index) pairs."""
    det_boxes = np.asarray(det_boxes, float).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4)
    if len(det_boxes) == 0 or len(gt_boxes) == 0:
        return []
    iou = box_iou(det_boxes, gt_boxes)
    used, pairs = set(), []
    for d in np.argsort(-np.asarray(det_scores, float)):
        cand = [(iou[d, g], g) for g in range(len(gt_boxes)) if g not in used and iou[d, g] >= iou_thr]
        if cand:
            _, g = max(cand)
            used.add(g)
            pairs.append((int(d), int(g)))
    return pairs


def prf(n_tp: int, n_det: int, n_gt: int) -> dict:
    p = n_tp / n_det if n_det else 0.0
    r = n_tp / n_gt if n_gt else float("nan")
    f1 = 2 * p * r / (p + r) if n_gt and (p + r) > 0 else 0.0
    return {"precision": p, "recall": r, "f1": f1}

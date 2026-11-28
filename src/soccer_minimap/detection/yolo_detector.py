"""YOLO object detection wrapper (Ultralytics) returning project-level detections."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import REPO_ROOT

WEIGHTS_DIR = REPO_ROOT / "weights"


@dataclass(eq=False)   # compare by identity (numpy fields make value equality ambiguous)
class Detection:
    bbox: np.ndarray        # x1, y1, x2, y2 (pixels)
    score: float
    label: str              # project label, e.g. person / ball / player / goalkeeper / referee

    @property
    def foot_px(self) -> np.ndarray:
        """Bottom-centre of the box: the point where the person touches the ground."""
        x1, _, x2, y2 = self.bbox
        return np.array([(x1 + x2) / 2, y2], float)


def resolve_weights(weights: str | Path) -> Path:
    """Local path, or a bare name downloaded once into weights/: our trained weights from the
    shared Drive links in configs/weights.yaml (gdown), anything else as an Ultralytics asset."""
    p = Path(weights)
    if p.exists():
        return p
    if p.parent == Path("."):
        target = WEIGHTS_DIR / p.name
        if not target.exists():
            from ..config import load_config

            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            drive = (load_config("weights").get("drive") or {}).get(p.name)
            if drive:
                import gdown

                gdown.download(id=drive, output=str(target), quiet=False)
                if not target.exists():
                    raise FileNotFoundError(f"download of {p.name} from Drive failed (is the link public?)")
            else:
                from ultralytics.utils.downloads import attempt_download_asset

                attempt_download_asset(target)
        return target
    raise FileNotFoundError(weights)


class YoloDetector:
    def __init__(self, weights: str | Path, class_map: dict[str, str], imgsz: int = 1280,
                 conf: float = 0.25, iou: float = 0.5, device="cpu", agnostic_nms: bool = False):
        from ultralytics import YOLO

        self.model = YOLO(str(resolve_weights(weights)))
        self.class_map = class_map
        self.kwargs = {"imgsz": imgsz, "conf": conf, "iou": iou, "device": device, "verbose": False,
                       "agnostic_nms": agnostic_nms}
        names = self.model.names
        self._keep = {i: class_map[n] for i, n in names.items() if n in class_map}
        if not self._keep:
            raise ValueError(f"none of {list(class_map)} is a class of this model: {list(names.values())}")

    @classmethod
    def from_config(cls, cfg: dict) -> "YoloDetector":
        d = cfg["detector"]
        return cls(d["weights"], d["class_map"], d["imgsz"], d["conf"], d["iou"], d["device"],
                   d.get("agnostic_nms", False))

    def __call__(self, img_bgr: np.ndarray) -> list[Detection]:
        res = self.model.predict(img_bgr, classes=list(self._keep), **self.kwargs)[0]
        boxes = res.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        return [Detection(b, float(s), self._keep[c]) for b, s, c in zip(xyxy, conf, cls) if c in self._keep]


def filter_by_mask(dets: list[Detection], mask: np.ndarray, dilate_px: int = 0) -> list[Detection]:
    """Keep detections whose foot point lies on the pitch mask (people off the pitch -
    coaches, stewards, spectators - are not annotated and are not wanted)."""
    if dilate_px > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2))
    h, w = mask.shape[:2]
    keep = []
    for d in dets:
        x, y = np.round(d.foot_px).astype(int)
        if 0 <= x < w and 0 <= y < h and mask[min(y, h - 1), x] > 0:
            keep.append(d)
        elif y >= h and 0 <= x < w and mask[h - 1, x] > 0:   # feet cut off by the bottom border
            keep.append(d)
    return keep


def draw_detections(img: np.ndarray, dets: list[Detection], colors: dict[str, tuple] | None = None) -> np.ndarray:
    colors = colors or {"person": (0, 255, 255), "ball": (0, 140, 255)}
    out = img.copy()
    for d in dets:
        c = colors.get(d.label, (255, 255, 255))
        x1, y1, x2, y2 = np.round(d.bbox).astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        cv2.circle(out, tuple(np.round(d.foot_px).astype(int)), 4, (0, 0, 255), -1)
    return out

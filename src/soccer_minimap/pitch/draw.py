"""Drawing: 2D minimap rendering and template overlay on camera images."""
from __future__ import annotations

import cv2
import numpy as np

from ..geometry import apply_homography
from .template import PitchTemplate

BGR = tuple[int, int, int]


class MinimapRenderer:
    """Renders the pitch model as a top-down image and maps metres -> pixels."""

    def __init__(
        self,
        template: PitchTemplate,
        scale_px_per_m: float = 8.0,
        margin_m: float = 4.0,
        line_thickness: int = 2,
        grass_bgr: BGR = (60, 140, 60),
        line_bgr: BGR = (255, 255, 255),
        keypoint_bgr: BGR = (0, 0, 255),
    ) -> None:
        self.template = template
        self.scale = float(scale_px_per_m)
        self.margin = float(margin_m)
        self.thickness = int(line_thickness)
        self.grass = tuple(int(c) for c in grass_bgr)
        self.line = tuple(int(c) for c in line_bgr)
        self.kp_color = tuple(int(c) for c in keypoint_bgr)
        d = template.dims
        self.size = (  # (width, height) in px
            int(round((d.length + 2 * self.margin) * self.scale)),
            int(round((d.width + 2 * self.margin) * self.scale)),
        )

    @classmethod
    def from_config(cls, template: PitchTemplate, cfg: dict) -> "MinimapRenderer":
        return cls(template, **cfg.get("minimap", {}))

    def to_px(self, pts_m: np.ndarray) -> np.ndarray:
        """Pitch metres (N, 2) -> minimap pixel coordinates (N, 2), float."""
        return (np.asarray(pts_m, float).reshape(-1, 2) + self.margin) * self.scale

    def draw_pitch(self) -> np.ndarray:
        img = np.full((self.size[1], self.size[0], 3), self.grass, np.uint8)
        for _, poly in self.template.polylines(step=0.25):
            px = np.round(self.to_px(poly)).astype(np.int32)
            cv2.polylines(img, [px], False, self.line, self.thickness, cv2.LINE_AA)
        for k in self.template.keypoints:
            if k.kind == "spot":
                c = tuple(np.round(self.to_px(k.xy)[0]).astype(int))
                cv2.circle(img, c, max(2, self.thickness + 1), self.line, -1, cv2.LINE_AA)
        return img

    def draw_keypoints(self, img: np.ndarray, show_ids: bool = True) -> np.ndarray:
        out = img.copy()
        for k in self.template.keypoints:
            c = tuple(np.round(self.to_px(k.xy)[0]).astype(int))
            cv2.circle(out, c, 5, self.kp_color, -1, cv2.LINE_AA)
            if show_ids:
                cv2.putText(out, str(k.id), (c[0] + 5, c[1] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(out, str(k.id), (c[0] + 5, c[1] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def draw_points(self, img: np.ndarray, pts_m: np.ndarray, colors: list[BGR] | BGR = (0, 0, 255),
                    radius: int = 7, labels: list[str] | None = None) -> np.ndarray:
        """Draw objects (players, ball) given in pitch metres. NaN points are skipped."""
        out = img.copy()
        pts = self.to_px(pts_m)
        cols = colors if isinstance(colors, list) else [colors] * len(pts)
        for i, (p, col) in enumerate(zip(pts, cols)):
            if not np.all(np.isfinite(p)):
                continue
            c = tuple(np.round(p).astype(int))
            cv2.circle(out, c, radius, tuple(int(v) for v in col), -1, cv2.LINE_AA)
            cv2.circle(out, c, radius, (0, 0, 0), 1, cv2.LINE_AA)
            if labels:
                cv2.putText(out, labels[i], (c[0] - radius, c[1] - radius - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        return out


def overlay_template_on_image(image: np.ndarray, H_img_to_pitch: np.ndarray, template: PitchTemplate,
                              color: BGR = (0, 0, 255), thickness: int = 2, step: float = 0.25,
                              ref_px: tuple[float, float] | None = None) -> np.ndarray:
    """Project the pitch lines into the image with H^-1 and draw them.

    This is the main visual check of a homography (and of a dataset's H
    convention): the red lines must sit on the painted white lines.

    `ref_px` is an image pixel known to show the pitch (default: bottom centre);
    pitch points on the opposite side of the camera are not drawn.
    """
    out = image.copy()
    h, w = image.shape[:2]
    ref_px = ref_px if ref_px is not None else (w / 2, h - 1)
    ref_pitch = apply_homography(H_img_to_pitch, np.array(ref_px))[0]
    H_inv = np.linalg.inv(H_img_to_pitch)
    for _, poly in template.polylines(step):
        px, valid = apply_homography(H_inv, poly, return_valid=True, ref=ref_pitch)
        # split the polyline wherever a point is invalid (behind the camera)
        run: list[np.ndarray] = []
        for p, ok in zip(px, valid):
            if ok and np.all(np.abs(p) < 1e5):
                run.append(p)
            elif len(run) > 1:
                cv2.polylines(out, [np.round(run).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
                run = []
            else:
                run = []
        if len(run) > 1:
            cv2.polylines(out, [np.round(run).astype(np.int32)], False, color, thickness, cv2.LINE_AA)
    return out

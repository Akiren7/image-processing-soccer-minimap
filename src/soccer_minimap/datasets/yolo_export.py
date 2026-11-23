"""Export SoccerNet-GSR clips as Ultralytics YOLO datasets.

Two datasets can be written from the same frames:

* **detection**: classes player / goalkeeper / referee / ball, boxes from the GSR labels
  (the "other" role is left out);
* **pitch keypoints (method M2)**: one "pitch" object per frame whose 39 keypoints are
  the template keypoints (pitch/template.py) projected into the image with the reference
  homography (`gt_homography`, fitted to the hand-annotated pitch lines). Frames without a
  reliable reference homography are left out of this dataset. No manual labelling.

Frames are read straight out of a split zip (a local file, or the remote zip on Hugging
Face through remotezip) or from an extracted directory, resized and written as JPEG.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from ..geometry import apply_homography
from ..pitch.template import PitchTemplate
from .soccernet_gsr import PITCH_LENGTH, PITCH_WIDTH, GSRFrame, GSRSequence, gt_homography

DET_CLASSES = ("player", "goalkeeper", "referee", "ball")
LABELS_FILE = "Labels-GameState.json"


# ----------------------------------------------------------------------------- sources
class ZipSource:
    """Clips inside a GSR split zip: a local path, or an http(s) URL read with remotezip."""

    def __init__(self, path_or_url):
        s = str(path_or_url)
        if s.startswith(("http://", "https://")):
            from remotezip import RemoteZip

            self.zf = RemoteZip(s)
        else:
            self.zf = zipfile.ZipFile(s)
        # works whether or not the zip has a top-level folder above the clip folders
        self._labels = {Path(n).parent.name: n for n in self.zf.namelist() if n.endswith(LABELS_FILE)}

    def clips(self) -> list[str]:
        return sorted(self._labels)

    def labels(self, clip: str) -> dict:
        return json.loads(self.zf.read(self._labels[clip]))

    def image_bytes(self, clip: str, frame: int) -> bytes | None:
        name = self._labels[clip][: -len(LABELS_FILE)] + f"img1/{frame:06d}.jpg"
        try:
            return self.zf.read(name)
        except KeyError:
            return None

    def close(self) -> None:
        self.zf.close()


class DirSource:
    """Clips already on disk: <root>/<clip>/Labels-GameState.json and <clip>/img1/*.jpg."""

    def __init__(self, root):
        self.root = Path(root)

    def clips(self) -> list[str]:
        return sorted(p.parent.name for p in self.root.glob(f"*/{LABELS_FILE}"))

    def labels(self, clip: str) -> dict:
        return json.loads((self.root / clip / LABELS_FILE).read_text(encoding="utf-8"))

    def image_bytes(self, clip: str, frame: int) -> bytes | None:
        p = self.root / clip / "img1" / f"{frame:06d}.jpg"
        return p.read_bytes() if p.exists() else None

    def close(self) -> None:
        pass


# ----------------------------------------------------------------------------- labels
def detection_label_lines(frame: GSRFrame, classes=DET_CLASSES) -> list[str]:
    """YOLO detection lines `cls cx cy w h` (normalised) for one frame."""
    W, H = frame.width, frame.height
    lines = []
    for o in frame.objects:
        if o.role not in classes:
            continue
        x, y, w, h = map(float, o.bbox)
        x0, y0 = max(x, 0.0), max(y, 0.0)
        x1, y1 = min(x + w, W), min(y + h, H)
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
        lines.append(f"{classes.index(o.role)} {cx:.6f} {cy:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    return lines


def pitch_box(H: np.ndarray, size: tuple[int, int], grid: tuple[int, int] = (48, 27),
              margin_m: float = 1.0) -> tuple[float, float, float, float] | None:
    """Image box (x0, y0, x1, y1) of the part of the image that shows the pitch: image grid
    points mapped with H that land on the pitch (+ margin). None if no grid point does."""
    W, Hh = size
    xs = np.linspace(0, W - 1, grid[0])
    ys = np.linspace(0, Hh - 1, grid[1])
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    pitch = apply_homography(H, pts, ref=(W / 2, Hh - 1))
    on = np.isfinite(pitch).all(1)
    on[on] = ((pitch[on, 0] >= -margin_m) & (pitch[on, 0] <= PITCH_LENGTH + margin_m)
              & (pitch[on, 1] >= -margin_m) & (pitch[on, 1] <= PITCH_WIDTH + margin_m))
    if not on.any():
        return None
    sel = pts[on]
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]  # grow by one cell: the true border lies between grid points
    return (max(sel[:, 0].min() - dx, 0.0), max(sel[:, 1].min() - dy, 0.0),
            min(sel[:, 0].max() + dx, W - 1.0), min(sel[:, 1].max() + dy, Hh - 1.0))


def project_keypoints(H: np.ndarray, size: tuple[int, int], template: PitchTemplate) -> tuple[np.ndarray, np.ndarray]:
    """Template keypoints in image pixels (K, 2) and a visibility mask (inside the image and
    in front of the camera)."""
    W, Hh = size
    ref_pitch = apply_homography(H, np.array([[W / 2, Hh - 1]]))[0]  # bottom-centre pixel shows grass
    kp = apply_homography(np.linalg.inv(H), template.keypoint_array(), ref=ref_pitch)
    vis = np.isfinite(kp).all(1)
    vis[vis] = (kp[vis, 0] >= 0) & (kp[vis, 0] < W) & (kp[vis, 1] >= 0) & (kp[vis, 1] < Hh)
    return kp, vis


def pose_label_line(H: np.ndarray, size: tuple[int, int], template: PitchTemplate) -> str | None:
    """YOLO-pose line `0 cx cy w h x1 y1 v1 ... xK yK vK` (normalised; v = 2 visible, 0 not),
    or None if the pitch is not in the image."""
    W, Hh = size
    box = pitch_box(H, size)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    kp, vis = project_keypoints(H, size, template)
    parts = [f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / Hh:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / Hh:.6f}"]
    for (x, y), v in zip(kp, vis):
        parts.append(f"{x / W:.6f} {y / Hh:.6f} 2" if v else "0 0 0")
    return " ".join(parts)


# ----------------------------------------------------------------------------- export
@dataclass
class ExportStats:
    frames: int = 0
    missing_images: int = 0
    boxes: dict = field(default_factory=lambda: {c: 0 for c in DET_CLASSES})
    pose_frames: int = 0
    pose_skipped: int = 0
    visible_keypoints: list = field(default_factory=list)

    def summary(self) -> str:
        s = f"{self.frames} frames"
        if self.missing_images:
            s += f" ({self.missing_images} without image skipped)"
        s += " | boxes " + ", ".join(f"{k} {v}" for k, v in self.boxes.items())
        if self.pose_frames or self.pose_skipped:
            kv = np.median(self.visible_keypoints) if self.visible_keypoints else 0
            s += (f" | pose: {self.pose_frames} frames, {self.pose_skipped} without reference H,"
                  f" median {kv:.0f} visible keypoints")
        return s


def _resize_jpeg(data: bytes, long_side: int | None, quality: int) -> bytes:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if long_side and max(img.shape[:2]) > long_side:
        s = long_side / max(img.shape[:2])
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def export_split(source, out_split: str, frame_step: int, clips=None, detect_root=None, pose_root=None,
                 long_side: int | None = 1280, jpeg_quality: int = 90, max_rms_m: float = 0.5,
                 first_frame: int = 1, progress: bool = True) -> ExportStats:
    """Write frames first_frame, first_frame + step, ... of each clip as
    <root>/images/<out_split>/<clip>_<frame>.jpg with labels in <root>/labels/<out_split>/.
    `detect_root` and/or `pose_root` select which datasets are written."""
    if detect_root is None and pose_root is None:
        raise ValueError("give detect_root and/or pose_root")
    template = PitchTemplate()
    roots = [Path(r) for r in (detect_root, pose_root) if r is not None]
    for r in roots:
        (r / "images" / out_split).mkdir(parents=True, exist_ok=True)
        (r / "labels" / out_split).mkdir(parents=True, exist_ok=True)
    stats = ExportStats()
    clips = list(clips) if clips is not None else source.clips()
    bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=len(clips), desc=f"export {out_split}", unit="clip")
        except ImportError:
            pass
    for clip in clips:
        seq = GSRSequence(Path(clip), data=source.labels(clip))
        for fr in seq.all_frames:
            if (fr.frame - first_frame) % frame_step or fr.frame < first_frame:
                continue
            det_lines = detection_label_lines(fr) if detect_root is not None else None
            pose_line = None
            if pose_root is not None:
                H, _, _ = gt_homography(fr, template, max_rms_m=max_rms_m)
                pose_line = pose_label_line(H, (fr.width, fr.height), template) if H is not None else None
                if pose_line is None and detect_root is None:
                    stats.pose_skipped += 1
                    continue  # nothing to write for this frame; do not fetch the image
            data = source.image_bytes(clip, fr.frame)
            if data is None:
                stats.missing_images += 1
                continue
            jpg = _resize_jpeg(data, long_side, jpeg_quality)
            stem = f"{clip}_{fr.frame:06d}"
            stats.frames += 1
            if detect_root is not None:
                (Path(detect_root) / "images" / out_split / f"{stem}.jpg").write_bytes(jpg)
                (Path(detect_root) / "labels" / out_split / f"{stem}.txt").write_text(
                    "\n".join(det_lines) + ("\n" if det_lines else ""), encoding="utf-8")
                for line in det_lines:
                    stats.boxes[DET_CLASSES[int(line.split()[0])]] += 1
            if pose_root is not None:
                if pose_line is None:
                    stats.pose_skipped += 1
                else:
                    (Path(pose_root) / "images" / out_split / f"{stem}.jpg").write_bytes(jpg)
                    (Path(pose_root) / "labels" / out_split / f"{stem}.txt").write_text(pose_line + "\n", encoding="utf-8")
                    stats.pose_frames += 1
                    stats.visible_keypoints.append(pose_line.split()[7::3].count("2"))
        if bar is not None:
            bar.update(1)
            bar.set_postfix_str(f"{stats.frames} frames")
    if bar is not None:
        bar.close()
    return stats


def write_data_yaml(root, kind: str, train: str = "train", val: str = "val") -> Path:
    """data.yaml for Ultralytics. kind = "detect" or "pose"."""
    root = Path(root).resolve()
    cfg = {"path": root.as_posix(), "train": f"images/{train}", "val": f"images/{val}"}
    if kind == "detect":
        cfg["names"] = dict(enumerate(DET_CLASSES))
    elif kind == "pose":
        t = PitchTemplate()
        cfg["kpt_shape"] = [len(t.keypoints), 3]
        cfg["flip_idx"] = t.flip_index()
        cfg["names"] = {0: "pitch"}
    else:
        raise ValueError(kind)
    out = root / "data.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out

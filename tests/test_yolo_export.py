"""YOLO dataset export (detector + M2 keypoint labels) and M2 homography from keypoints,
on a synthetic GSR clip whose camera is known exactly."""
import cv2
import numpy as np
import yaml

from soccer_minimap.calibration.keypoint_model import homography_from_keypoints
from soccer_minimap.datasets.soccernet_gsr import GSR_LINE_TO_TEMPLATE, GSRSequence
from soccer_minimap.datasets.yolo_export import (DET_CLASSES, detection_label_lines, export_split, pitch_box,
                                                 pose_label_line, project_keypoints, write_data_yaml)
from soccer_minimap.eval.calibration_metrics import grid_error
from soccer_minimap.geometry import apply_homography
from soccer_minimap.io import imread
from soccer_minimap.pitch.template import PitchTemplate

W, H_IMG = 1920, 1080
TPL = PitchTemplate()
# whole pitch seen as a trapezoid (far touchline at the top): image px -> pitch m
H_TRUE = cv2.getPerspectiveTransform(
    np.float32([[300, 200], [1620, 200], [1900, 1000], [20, 1000]]),
    np.float32([[0, 0], [105, 0], [105, 68], [0, 68]])).astype(float)


def synthetic_labels(H=H_TRUE, n_frames=3):
    """Minimal Labels-GameState.json: people boxes + annotated lines rendered with H."""
    elems = {e.name: e for e in TPL.elements}
    Hinv = np.linalg.inv(H)
    lines = {}
    for gsr_name, t_name in GSR_LINE_TO_TEMPLATE.items():
        img = apply_homography(Hinv, elems[t_name].sample(1.0))
        img = img[np.isfinite(img).all(1)]
        lines[gsr_name] = [{"x": x / W, "y": y / H_IMG} for x, y in img]
    images, anns = [], []
    for i in range(1, n_frames + 1):
        iid = f"img{i}"
        images.append({"image_id": iid, "file_name": f"{i:06d}.jpg", "width": W, "height": H_IMG})
        objs = [("player", (900, 500, 40, 90)), ("goalkeeper", (100, 600, 40, 90)),
                ("referee", (1200, 400, 40, 90)), ("ball", (1910, 700, 20, 20)),  # ball cut by the border
                ("other", (500, 300, 40, 90)), ("player", (1919.5, 10, 30, 50))]  # degenerate after clipping
        for k, (role, (x, y, w, h)) in enumerate(objs):
            anns.append({"image_id": iid, "supercategory": "object", "track_id": k,
                         "attributes": {"role": role, "team": None, "jersey": None},
                         "bbox_image": {"x": x, "y": y, "w": w, "h": h}, "bbox_pitch": None})
        anns.append({"image_id": iid, "supercategory": "pitch", "lines": lines})
    return {"info": {"name": "SNGS-999", "seq_length": n_frames}, "images": images, "annotations": anns}


class FakeSource:
    def __init__(self):
        self.data = synthetic_labels()
        ok, buf = cv2.imencode(".jpg", np.full((H_IMG, W, 3), 90, np.uint8))
        self.jpg = buf.tobytes()
        self.fetched = []

    def clips(self):
        return ["SNGS-999"]

    def labels(self, clip):
        return self.data

    def image_bytes(self, clip, frame):
        self.fetched.append(frame)
        return self.jpg


def test_detection_labels_clip_and_filter():
    fr = GSRSequence("SNGS-999", data=synthetic_labels(n_frames=1)).all_frames[0]
    lines = detection_label_lines(fr)
    cls = [int(l.split()[0]) for l in lines]
    assert cls == [0, 1, 2, 3]  # "other" left out, the degenerate box skipped
    c, cx, cy, w, h = map(float, lines[3].split())  # ball clipped to x in [1910, 1920]
    assert abs(w * W - 10) < 1e-3 and abs((cx - w / 2) * W - 1910) < 1e-3
    for l in lines:
        assert all(0 <= v <= 1 for v in map(float, l.split()[1:]))


def test_pose_label_reprojects_to_template():
    line = pose_label_line(H_TRUE, (W, H_IMG), TPL)
    v = np.array(line.split(), float)
    assert v[0] == 0 and len(v) == 5 + 3 * len(TPL.keypoints)
    kp = v[5:].reshape(-1, 3)
    assert (kp[:, 2] == 2).all()  # the whole pitch is in view
    back = apply_homography(H_TRUE, kp[:, :2] * [W, H_IMG])
    assert np.abs(back - TPL.keypoint_array()).max() < 0.02  # metres (labels rounded to 1e-6)
    x0, y0, x1, y1 = pitch_box(H_TRUE, (W, H_IMG))
    assert x0 < 60 and x1 > 1860 and 150 < y0 < 230 and y1 > 990


def test_keypoints_behind_camera_are_invisible():
    # zoomed view of the left penalty area: most keypoints are outside the image
    H = cv2.getPerspectiveTransform(np.float32([[200, 300], [1700, 300], [1900, 1000], [0, 1000]]),
                                    np.float32([[0, 13.84], [16.5, 13.84], [16.5, 54.16], [0, 54.16]])).astype(float)
    kp, vis = project_keypoints(H, (W, H_IMG), TPL)
    assert 4 <= vis.sum() < len(TPL.keypoints)
    assert (kp[vis, 0] >= 0).all() and (kp[vis, 0] < W).all()


def test_export_split_writes_both_datasets(tmp_path):
    src = FakeSource()
    st = export_split(src, "train", frame_step=2, detect_root=tmp_path / "det", pose_root=tmp_path / "pose",
                      long_side=640, progress=False)
    assert st.frames == 2 and st.pose_frames == 2 and src.fetched == [1, 3]
    assert st.boxes == {c: 2 for c in DET_CLASSES}
    img = imread(tmp_path / "det/images/train/SNGS-999_000001.jpg")  # cv2.imread fails on non-ASCII paths
    assert img.shape[:2] == (360, 640)
    assert (tmp_path / "pose/labels/train/SNGS-999_000003.txt").exists()
    y = yaml.safe_load(write_data_yaml(tmp_path / "pose", "pose").read_text(encoding="utf-8"))
    flip = y["flip_idx"]
    assert y["kpt_shape"] == [39, 3] and sorted(flip) == list(range(39))
    assert [flip[i] for i in flip] == list(range(39))  # flipping twice is the identity
    yd = yaml.safe_load(write_data_yaml(tmp_path / "det", "detect").read_text(encoding="utf-8"))
    assert list(yd["names"].values()) == list(DET_CLASSES)


def test_homography_from_keypoints_recovers_camera():
    kp, vis = project_keypoints(H_TRUE, (W, H_IMG), TPL)
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.6, 1.0, len(kp))
    conf[::3] = 0.1                          # a third of the keypoints not confident
    noisy = kp + rng.normal(0, 1.0, kp.shape)
    noisy[5] += 300                           # one confident outlier
    conf[5] = 0.9
    H, n = homography_from_keypoints(noisy, conf, TPL)
    assert H is not None and n >= 20
    assert grid_error(H, H_TRUE, W, H_IMG) < 0.3


def test_homography_from_keypoints_rejects_collinear():
    kp, _ = project_keypoints(H_TRUE, (W, H_IMG), TPL)
    on_halfway = np.isclose(TPL.keypoint_array()[:, 0], 52.5)
    conf = on_halfway.astype(float)
    assert on_halfway.sum() >= 4
    H, _ = homography_from_keypoints(kp, conf, TPL)
    assert H is None

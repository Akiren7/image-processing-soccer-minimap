"""SoccerNet Game State Reconstruction (SN-GSR-2025) loader.

The dataset is public on Hugging Face (no NDA): SoccerNet/SN-GSR-2025, licence GPL-3.0.
Each split is one large zip (train 9.8 GB, valid 11.2 GB, test 8.9 GB) containing
30-second clips:

    SNGS-XXX/Labels-GameState.json
    SNGS-XXX/img1/000001.jpg ... 000750.jpg      (1920x1080, 25 fps)

Hugging Face serves byte ranges, so `download_sequence` reads only the requested
files out of the remote zip (remotezip) instead of downloading the whole split.

Per frame the labels contain
  * objects: player / goalkeeper / referee / ball / other, with image box,
    team side ("left" / "right"), jersey number and the ground-truth position on the
    pitch (`bbox_pitch`, metres);
  * pitch: hand-annotated painted lines as polylines in normalised image coordinates.

GSR pitch coordinates have their origin at the centre spot (x along the length,
y along the width, +y towards the near/bottom touchline). `gsr_to_pitch` converts
them to the project convention (origin top-left corner). The conversion and the line
name mapping below are verified by scripts/check_gsr_convention.py.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import REPO_ROOT
from ..io import imread

HF_REPO = "SoccerNet/SN-GSR-2025"
DEFAULT_ROOT = REPO_ROOT / "data" / "soccernet_gsr"
PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0

# GSR line name -> our template element name (pitch/template.py).
# Goal posts and crossbars are not on the ground plane and have no template element.
GSR_LINE_TO_TEMPLATE = {
    "Side line top": "touchline_T",
    "Side line bottom": "touchline_B",
    "Side line left": "goal_line_L",
    "Side line right": "goal_line_R",
    "Middle line": "halfway_line",
    "Big rect. left top": "L_penalty_area_side_T",
    "Big rect. left main": "L_penalty_area_front",
    "Big rect. left bottom": "L_penalty_area_side_B",
    "Big rect. right top": "R_penalty_area_side_T",
    "Big rect. right main": "R_penalty_area_front",
    "Big rect. right bottom": "R_penalty_area_side_B",
    "Small rect. left top": "L_goal_area_side_T",
    "Small rect. left main": "L_goal_area_front",
    "Small rect. left bottom": "L_goal_area_side_B",
    "Small rect. right top": "R_goal_area_side_T",
    "Small rect. right main": "R_goal_area_front",
    "Small rect. right bottom": "R_goal_area_side_B",
    "Circle central": "centre_circle",
    "Circle left": "L_penalty_arc",
    "Circle right": "R_penalty_arc",
}


def zip_url(split: str) -> str:
    return f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{split}.zip"


def gsr_to_pitch(xy) -> np.ndarray:
    """GSR pitch coordinates (origin centre spot) -> project convention (origin top-left)."""
    xy = np.asarray(xy, float)
    return xy + np.array([PITCH_LENGTH / 2, PITCH_WIDTH / 2])


# --------------------------------------------------------------------------- download
def list_sequences(split: str = "valid") -> list[str]:
    from remotezip import RemoteZip

    with RemoteZip(zip_url(split)) as z:
        return sorted({n.split("/")[0] for n in z.namelist() if n.startswith("SNGS-")})


def download_sequence(seq: str, split: str = "valid", root: str | Path = DEFAULT_ROOT,
                      frame_step: int = 1, max_frames: int | None = None,
                      frames: list[int] | None = None, verbose: bool = True, workers: int = 8) -> Path:
    """Fetch the labels and a subset of frames of one clip from the remote zip.

    Frames 1, 1+step, 1+2*step, ... (1-based, as in the file names) are fetched, or
    exactly `frames` if given. Files already on disk are skipped, so the call is
    cheap to repeat. A single remote read takes ~2 s (latency, not bandwidth), so frames
    are fetched by `workers` threads, each with its own connection. Returns the local
    sequence directory.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from remotezip import RemoteZip

    seq_dir = Path(root) / split / seq
    (seq_dir / "img1").mkdir(parents=True, exist_ok=True)
    labels = seq_dir / "Labels-GameState.json"
    if labels.exists() and frames is not None and max_frames is None:
        # everything already on disk -> no connection (opening the remote zip alone takes seconds)
        if all((seq_dir / "img1" / f"{f:06d}.jpg").exists() for f in frames):
            return seq_dir
    with RemoteZip(zip_url(split)) as z:
        if not labels.exists():
            labels.write_bytes(z.read(f"{seq}/Labels-GameState.json"))
        n_total = json.loads(labels.read_text(encoding="utf-8"))["info"]["seq_length"]
        wanted = frames if frames is not None else list(range(1, int(n_total) + 1, frame_step))
        if max_frames is not None:
            wanted = wanted[:max_frames]
        todo = [f for f in wanted if not (seq_dir / "img1" / f"{f:06d}.jpg").exists()]
        local = threading.local()

        def fetch(f: int) -> None:
            zz = z if workers <= 1 else getattr(local, "z", None)
            if zz is None:
                zz = local.z = RemoteZip(zip_url(split))
            tmp = seq_dir / "img1" / f"{f:06d}.jpg.part"     # written atomically: no half files
            tmp.write_bytes(zz.read(f"{seq}/img1/{f:06d}.jpg"))
            tmp.replace(seq_dir / "img1" / f"{f:06d}.jpg")

        bar = None
        if verbose and todo:
            try:
                from tqdm.auto import tqdm
                bar = tqdm(total=len(todo), desc=f"{split}/{seq}", unit="frame")
            except ImportError:
                pass
        if workers <= 1:
            for f in todo:
                fetch(f)
                bar is not None and bar.update(1)
        else:
            with ThreadPoolExecutor(workers) as ex:
                for _ in ex.map(fetch, todo):
                    bar is not None and bar.update(1)
        if bar is not None:
            bar.close()
    if verbose:
        try:
            shown = seq_dir.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            shown = str(seq_dir)
        print(f"{shown}: {len(wanted)} frames ({len(todo)} downloaded now)")
    return seq_dir


# ----------------------------------------------------------------------------- parsing
@dataclass
class GSRObject:
    track_id: int
    role: str                      # player / goalkeeper / referee / ball / other
    team: str | None               # "left" / "right" (side the team attacks towards) or None
    jersey: str | None
    bbox: tuple[int, int, int, int]  # x, y, w, h in pixels
    pitch_xy: np.ndarray | None    # ground-truth foot position, project convention (m)

    @property
    def foot_px(self) -> np.ndarray:
        """Bottom-centre of the box: the image point that touches the ground."""
        x, y, w, h = self.bbox
        return np.array([x + w / 2, y + h], float)


@dataclass
class GSRFrame:
    frame: int                     # 1-based frame number (file 000001.jpg is frame 1)
    image_path: Path
    width: int
    height: int
    objects: list[GSRObject] = field(default_factory=list)
    lines: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (N, 2) pixels


class GSRSequence:
    """One downloaded clip. Indexing returns only frames whose image is on disk."""

    def __init__(self, seq_dir: str | Path, data: dict | None = None):
        """`data` is the parsed Labels-GameState.json; read from `seq_dir` if not given
        (passing it lets labels be parsed straight out of a zip, without images on disk)."""
        self.dir = Path(seq_dir)
        if data is None:
            data = json.loads((self.dir / "Labels-GameState.json").read_text(encoding="utf-8"))
        self.info = data["info"]
        self.name = self.info["name"]
        images = {im["image_id"]: im for im in data["images"]}
        frames: dict[str, GSRFrame] = {}
        for im in data["images"]:
            n = int(Path(im["file_name"]).stem)
            frames[im["image_id"]] = GSRFrame(n, self.dir / "img1" / im["file_name"], im["width"], im["height"])
        for a in data["annotations"]:
            fr = frames.get(a["image_id"])
            if fr is None:
                continue
            if a["supercategory"] == "object":
                bp = a.get("bbox_pitch")
                pitch = None
                if bp and bp.get("x_bottom_middle") is not None:
                    pitch = gsr_to_pitch([bp["x_bottom_middle"], bp["y_bottom_middle"]])
                b = a["bbox_image"]
                attr = a.get("attributes") or {}
                fr.objects.append(GSRObject(a["track_id"], attr.get("role"), attr.get("team"),
                                            attr.get("jersey"), (b["x"], b["y"], b["w"], b["h"]), pitch))
            elif a["supercategory"] == "pitch":
                im = images[a["image_id"]]
                scale = np.array([im["width"], im["height"]], float)
                fr.lines = {name: np.array([[p["x"], p["y"]] for p in pts], float) * scale
                            for name, pts in a["lines"].items()}
        self._all = sorted(frames.values(), key=lambda f: f.frame)
        self.frames = [f for f in self._all if f.image_path.exists()]

    @property
    def all_frames(self) -> list[GSRFrame]:
        """Every labelled frame of the clip, whether or not its image is on disk."""
        return self._all

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, i: int) -> GSRFrame:
        return self.frames[i]

    def image(self, i: int) -> np.ndarray:
        return imread(self.frames[i].image_path)

    def __repr__(self) -> str:
        return f"GSRSequence({self.name}, {len(self.frames)}/{len(self._all)} frames on disk)"


PEOPLE_ROLES = ("player", "goalkeeper", "referee")


def homography_from_annotated_lines(frame: GSRFrame, template=None, margin: float = 0.5):
    """Ground-truth-like homography (image px -> pitch m) from the hand-annotated pitch
    lines: each annotated straight line is fitted, labelled with its template line, and
    all x-line / y-line intersections are used as correspondences.
    Returns (H or None, number of correspondences). Needs >= 2 x-lines and >= 2 y-lines,
    so very close views often have no line-based homography."""
    from ..calibration.homography import fit_line, homography_from_labeled_lines, template_axis_lines
    from ..pitch.template import PitchTemplate

    axis = template_axis_lines(template or PitchTemplate())
    labeled = []
    for name, pts in frame.lines.items():
        t = GSR_LINE_TO_TEMPLATE.get(name)
        if t in axis and len(pts) >= 2:
            labeled.append((fit_line(pts), *axis[t]))
    return homography_from_labeled_lines(labeled, (frame.width, frame.height), margin)


def gt_homography(frame: GSRFrame, template=None, max_rms_m: float = 0.5, min_points: int = 8):
    """Reference homography for evaluation and for generating keypoint labels.

    1. initialise from the annotated line intersections (or, if there are too few lines,
       from the players' annotated foot points / pitch positions);
    2. refine with *all* annotated points - straight lines and circles - by minimising
       their distance to the template elements (robust least squares, metres);
    3. accept only if the rms residual is below `max_rms_m`.
    Returns (H or None, rms in m, source: "lines" / "players" / None)."""
    from ..calibration.homography import refine_homography
    from ..pitch.template import PitchTemplate

    template = template or PitchTemplate()
    elems = {e.name: e for e in template.elements}
    groups = [(pts, elems[GSR_LINE_TO_TEMPLATE[n]]) for n, pts in frame.lines.items()
              if n in GSR_LINE_TO_TEMPLATE and len(pts) >= 2]
    if sum(len(p) for p, _ in groups) < min_points or len(groups) < 3:
        return None, float("nan"), None
    H0, _ = homography_from_annotated_lines(frame, template)
    source = "lines"
    if H0 is None:
        H0, _ = fit_homography_from_players(frame)
        source = "players"
    if H0 is None:
        return None, float("nan"), None
    H, rms = refine_homography(H0, groups)
    return (H, rms, source) if rms <= max_rms_m else (None, rms, source)


def fit_homography_from_players(frame: GSRFrame, ransac_thresh_m: float = 0.5, min_points: int = 6):
    """'Oracle' homography (image px -> pitch m) fitted with RANSAC on the annotated
    foot points and ground-truth pitch positions of the people in the frame.

    Used as a stand-in for a ground-truth camera calibration: it isolates detection
    errors from calibration errors. Returns (H or None, number of inliers)."""
    import cv2

    objs = [o for o in frame.objects if o.role in PEOPLE_ROLES and o.pitch_xy is not None
            and -5 <= o.pitch_xy[0] <= PITCH_LENGTH + 5 and -5 <= o.pitch_xy[1] <= PITCH_WIDTH + 5]
    if len(objs) < min_points:
        return None, 0
    src = np.array([o.foot_px for o in objs])
    dst = np.array([o.pitch_xy for o in objs])
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh_m)
    return H, (int(inl.sum()) if inl is not None else 0)

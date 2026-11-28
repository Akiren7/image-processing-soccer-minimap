"""Collect sample photos and short videos for trying the demos (web app, notebooks).

    python scripts/make_demo_samples.py                    # default clips, see below
    python scripts/make_demo_samples.py --unseen SNGS-080  # other unseen clips

Writes to data/demo_samples/ (inside data/, so never committed):
  photos/   single SoccerNet-GSR frames (1920 x 1080 JPEG), three per clip (start, middle, end)
  videos/   whole 30 s clips as H.264 MP4 (1280 x 720, 25 fps)
  tabletop/ our own tabletop recordings from results/videos/ (if any)
  tested/   results of the web app Video tab (written by app/photo_demo_app.py)

File names say whether a clip was used to tune parameters ("tuning": SNGS-022/040/087) or not
("unseen"). The samples are only for trying things out: nothing here is used for training or
tuning. SoccerNet frames and videos made from them must not be shared publicly (licence).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from soccer_minimap.config import REPO_ROOT
from soccer_minimap.datasets.soccernet_gsr import DEFAULT_ROOT, download_sequence
from soccer_minimap.io import imread
from soccer_minimap.videoio import H264Writer

TUNING = ["SNGS-022", "SNGS-040", "SNGS-087"]
UNSEEN = ["SNGS-045", "SNGS-080"]          # valid clips of two different matches, never used for tuning
PHOTO_FRAMES = [1, 376, 701]
README = """Samples for trying the demos (made by scripts/make_demo_samples.py).

Only for testing the web app and notebooks: not used for training or for tuning parameters.
"tuning" clips (SNGS-022/040/087) were used to choose parameters, "unseen" clips were not.
SoccerNet-GSR frames and videos made from them must not be shared publicly (licence):
no GitHub, YouTube, LinkedIn.
"""


def encode_clip(seq_dir: Path, dst: Path, width: int = 1280, fps: float = 25.0) -> None:
    frames = sorted((seq_dir / "img1").glob("*.jpg"))
    writer = None
    for p in frames:
        img = imread(p)
        h = round(img.shape[0] * width / img.shape[1] / 2) * 2
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        if writer is None:
            writer = H264Writer(dst, fps, (width, h))
        writer.write(img)
    writer.close()
    print("video", dst.relative_to(REPO_ROOT).as_posix(), f"({len(frames)} frames)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--unseen", nargs="*", default=UNSEEN, help="valid clips to download completely")
    ap.add_argument("--tuning", nargs="*", default=TUNING, help="clips already on disk (used for tuning)")
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "demo_samples"))
    ap.add_argument("--no-videos", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    for sub in ("photos", "videos", "tabletop"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / "README.txt").write_text(README, encoding="utf-8")

    clips = [(c, "unseen") for c in args.unseen] + [(c, "tuning") for c in args.tuning]
    for clip, kind in clips:
        frames = None if not args.no_videos else PHOTO_FRAMES
        seq_dir = download_sequence(clip, "valid", DEFAULT_ROOT, frames=frames, workers=16)
        for f in PHOTO_FRAMES:
            src = seq_dir / "img1" / f"{f:06d}.jpg"
            shutil.copyfile(src, out / "photos" / f"{clip}_{kind}_{f:06d}.jpg")
        if not args.no_videos:
            dst = out / "videos" / f"{clip}_{kind}.mp4"
            if not dst.exists():
                encode_clip(seq_dir, dst)
    for rec in sorted((REPO_ROOT / "results" / "videos").glob("tabletop_*.mp4")):
        shutil.copyfile(rec, out / "tabletop" / rec.name)
    print("done:", out.relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()

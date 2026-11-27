"""Plain clip video with the frame number burned in, for marking when the ball is in the air.

The marker watches the video and writes one row per flight to a csv:
    clip,start_frame,end_frame
(start = last frame the ball touches the ground / a foot, end = first frame it is down again).
The csv is the ground truth for evaluating the flight detection (tracking/ball.py); SoccerNet's
own ball positions cannot be used for that, since they are projections too.

Output: results/videos/marking/<clip>.mp4 (never committed; SoccerNet licence) and an empty
results/tables/ball_flights_<split>_template.csv.

usage: python scripts/render_marking_video.py SNGS-087 SNGS-040 SNGS-022
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soccer_minimap.config import REPO_ROOT  # noqa: E402
from soccer_minimap.datasets.soccernet_gsr import DEFAULT_ROOT, GSRSequence  # noqa: E402
from soccer_minimap.io import imread  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--width", type=int, default=1280)
    args = ap.parse_args()
    out_dir = REPO_ROOT / "results" / "videos" / "marking"
    out_dir.mkdir(parents=True, exist_ok=True)
    for clip in args.clips:
        seq = GSRSequence(DEFAULT_ROOT / args.split / clip)
        frames = [f for f in seq.all_frames if f.image_path.exists()]
        if len(frames) < len(seq.all_frames):
            print(f"{clip}: only {len(frames)} of {len(seq.all_frames)} frames on disk (download them first)")
        h = int(round(frames[0].height * args.width / frames[0].width))
        tmp = Path(tempfile.mkdtemp()) / "v.mp4"          # ASCII path for cv2.VideoWriter
        vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (args.width, h))
        for f in frames:
            img = cv2.resize(imread(f.image_path), (args.width, h), interpolation=cv2.INTER_AREA)
            cv2.rectangle(img, (0, 0), (330, 50), (0, 0, 0), -1)
            cv2.putText(img, f"{clip}  frame {f.frame}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                        cv2.LINE_AA)
            vw.write(img)
        vw.release()
        shutil.move(str(tmp), str(out_dir / f"{clip}.mp4"))
        print("wrote", (out_dir / f"{clip}.mp4").relative_to(REPO_ROOT).as_posix())
    tpl = REPO_ROOT / "results" / "tables" / f"ball_flights_{args.split}_template.csv"
    if not tpl.exists():
        tpl.write_text("clip,start_frame,end_frame\n", encoding="utf-8")


if __name__ == "__main__":
    main()

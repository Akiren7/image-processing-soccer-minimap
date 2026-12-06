"""Minimap + heatmap video from any match video (no annotations needed).

    python scripts/process_video.py data/demo_samples/videos/SNGS-080_unseen.mp4
    python scripts/process_video.py my_match.mp4 --start 60 --duration 30 --fps 10 --calib-every 3

Steps (src/soccer_minimap/video_pipeline.py): frames resampled to --fps -> M1 homography on every
--calib-every-th frame + H2 smoothing -> YOLO people/ball -> ByteTrack -> T1 teams -> ball track
with flight correction -> minimap and heatmaps. Writes
  results/videos/<name>_minimap.mp4                      (H.264; never commit SoccerNet-derived videos)
  results/debug/video_files/<name>/final_heatmaps.png    closing screen of the video
  results/debug/video_files/<name>/summary.json          coverage, speed, distance per track
On a CPU about 0.5-0.7 s per processed frame (20 s at 10 fps = 200 frames ~ 2 min).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soccer_minimap import video_pipeline as vp  # noqa: E402
from soccer_minimap.config import REPO_ROOT, load_config  # noqa: E402
from soccer_minimap.io import imwrite  # noqa: E402
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0.0, help="start time (s)")
    ap.add_argument("--duration", type=float, default=20.0, help="seconds to process (0 = to the end)")
    ap.add_argument("--fps", type=float, default=10.0, help="processing frame rate")
    ap.add_argument("--calib-every", type=int, default=3, help="M1 on every k-th processed frame")
    ap.add_argument("--off-the-shelf", action="store_true", help="COCO YOLO instead of the fine-tuned detector")
    ap.add_argument("--drop-off-pitch-ball", action="store_true",
                    help="drop ball detections projected more than configs/tracking.yaml -> "
                         "ball.off_pitch_margin_m outside the lines (spare balls by the boards)")
    ap.add_argument("--name", default=None, help="output name (default: video file name)")
    args = ap.parse_args()

    name = args.name or re.sub(r"[^A-Za-z0-9_-]+", "_", Path(args.video).stem)
    cfg = vp.default_config()
    detector, weights = vp.make_detector(cfg["detection"], finetuned=not args.off_the_shelf)
    renderer = MinimapRenderer.from_config(PitchTemplate(), load_config("pitch"))
    out = REPO_ROOT / "results" / "videos" / f"{name}_minimap.mp4"
    last = [-1.0]

    def progress(frac, text):
        if frac - last[0] >= 0.05 or frac >= 0.999:
            last[0] = frac
            print(f"{100 * frac:3.0f}%  {text}", flush=True)

    res = vp.process_video(args.video, out, detector, cfg, renderer, vp.heatmap_style(), title=name,
                           progress=progress, fps=args.fps, start_s=args.start, max_s=args.duration or None,
                           calib_every=args.calib_every, weights_name=weights,
                           drop_off_pitch_ball=args.drop_off_pitch_ball)
    d = REPO_ROOT / "results" / "debug" / "video_files" / name
    d.mkdir(parents=True, exist_ok=True)
    imwrite(d / "final_heatmaps.png", res["final"])
    summ = {**vp.summary(res), "video": Path(args.video).name, "start_s": args.start, "fps": args.fps,
            "calib_every": args.calib_every, "weights": weights,
            "ball_detections": res["ball_detections"], "ball_dropped_off_pitch": res["ball_dropped_off_pitch"],
            "tracks": sorted(res["tracks"], key=lambda r: -r["observed_s"])}
    (d / "summary.json").write_text(json.dumps(summ, indent=1, default=float), encoding="utf-8")
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in summ.items() if k != "tracks"})
    print("video:", out.relative_to(REPO_ROOT).as_posix())
    print("final heatmaps:", (d / "final_heatmaps.png").relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()

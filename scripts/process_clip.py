"""Stage 1 of the video pipeline: per-frame calibration and detection for one clip.

For every frame of a SoccerNet-GSR clip (or every --every-th): M1 homography (accepted and
best hypothesis, score) and detections (people + ball, kept on the pitch mask). Results are
cached in results/debug/video/<clip>/frames_<tag>.pkl so that smoothing, tracking, team
assignment, heatmaps and rendering (scripts/analyze_clip.py) can be re-run without
recomputing them. Frames must be on disk (they are downloaded with --download).

usage:
  python scripts/process_clip.py SNGS-087 --download
  python scripts/process_clip.py SNGS-087 --weights weights/detector_gsr_best.pt --tag ft --reuse-m1 base
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soccer_minimap.calibration import classical_hough as ch  # noqa: E402
from soccer_minimap.calibration import pitch_mask as pm  # noqa: E402
from soccer_minimap.calibration.m1 import run_m1  # noqa: E402
from soccer_minimap.config import REPO_ROOT, load_config  # noqa: E402
from soccer_minimap.datasets.soccernet_gsr import DEFAULT_ROOT, GSRSequence, download_sequence  # noqa: E402
from soccer_minimap.detection.yolo_detector import YoloDetector  # noqa: E402
from soccer_minimap.io import imread  # noqa: E402
from soccer_minimap.photo_demo import detect  # noqa: E402
from soccer_minimap.pitch.template import PitchTemplate  # noqa: E402

LABELS = ("person", "player", "goalkeeper", "referee", "ball")
FINETUNED_MAP = {"player": "player", "goalkeeper": "goalkeeper", "referee": "referee", "ball": "ball"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--every", type=int, default=1, help="process every k-th frame")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--download", action="store_true", help="fetch the missing frames first")
    ap.add_argument("--weights", default=None, help="detector weights (default: configs/detection.yaml)")
    ap.add_argument("--no-m1", action="store_true", help="skip calibration (detections only)")
    ap.add_argument("--reuse-m1", default=None, metavar="TAG",
                    help="copy the M1 results from frames_<TAG>.pkl (calibration does not depend on the "
                         "detector), so only detection is re-run")
    ap.add_argument("--person-conf", type=float, default=0.25)
    ap.add_argument("--ball-conf", type=float, default=0.10, help="low on purpose: the ball tracker weighs confidence")
    ap.add_argument("--tag", default="base")
    args = ap.parse_args()

    if args.download:
        download_sequence(args.clip, args.split, frame_step=args.every, max_frames=args.max_frames)
    seq = GSRSequence(DEFAULT_ROOT / args.split / args.clip)
    frames = [f for f in seq.all_frames if (f.frame - 1) % args.every == 0][: args.max_frames]
    missing = [f.frame for f in frames if not f.image_path.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} frames are not on disk (first {missing[:3]}); run with --download")

    m1_cfg = load_config("calibration")["m1"]
    det_cfg = load_config("detection")
    if args.weights:
        det_cfg["detector"]["weights"] = args.weights
        det_cfg["detector"]["class_map"] = FINETUNED_MAP
    detector = YoloDetector.from_config(det_cfg)
    tpl = PitchTemplate()
    reuse = {}
    if args.reuse_m1:
        with open(REPO_ROOT / "results" / "debug" / "video" / args.clip / f"frames_{args.reuse_m1}.pkl", "rb") as f:
            reuse = {r["frame"]: r for r in pickle.load(f)["frames"]}
        if any(f.frame not in reuse for f in frames):
            raise SystemExit(f"frames_{args.reuse_m1}.pkl does not cover these frames")

    out = {"clip": args.clip, "split": args.split, "every": args.every, "tag": args.tag,
           "size": (frames[0].width, frames[0].height), "fps": 25.0, "frames": [],
           "weights": Path(det_cfg["detector"]["weights"]).name}
    t_start = time.time()
    for i, fr in enumerate(frames):
        img = imread(fr.image_path)
        t0 = time.time()
        if args.no_m1:
            res = {"H": None, "H_best": None, "score": np.nan, "status": "skipped", "mask": None}
        elif reuse:
            old = reuse[fr.frame]
            res = {k: old[k] for k in ("H", "H_best", "score", "status")}
            res["mask"] = pm.pitch_mask(ch.resize_to_width(img, m1_cfg["process_width"])[0], m1_cfg["pitch_mask"])
        else:
            res = run_m1(img, m1_cfg, tpl)
        t1 = time.time()
        mask = res["mask"] if res.get("mask") is not None else np.full((720, 1280), 255, np.uint8)
        dets = detect(detector, img, mask, det_cfg["filter"]["mask_dilate_px"], args.person_conf, args.ball_conf)
        t2 = time.time()
        arr = np.array([[*d.bbox, d.score, LABELS.index(d.label)] for d in dets], float).reshape(-1, 6)
        out["frames"].append({"frame": fr.frame, "H": res.get("H"), "H_best": res.get("H_best"),
                              "score": float(res.get("score", np.nan) or np.nan), "status": res.get("status"),
                              "dets": arr, "ms_m1": reuse[fr.frame]["ms_m1"] if reuse else 1000 * (t1 - t0),
                              "ms_det": 1000 * (t2 - t1)})
        if (i + 1) % 50 == 0 or i + 1 == len(frames):
            ok = np.mean([f["H"] is not None for f in out["frames"]])
            print(f"{args.clip}: {i + 1}/{len(frames)} frames, H found {ok:.0%}, "
                  f"{(time.time() - t_start) / (i + 1):.2f} s/frame", flush=True)
    d = REPO_ROOT / "results" / "debug" / "video" / args.clip
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"frames_{args.tag}.pkl"
    with open(p, "wb") as f:
        pickle.dump(out, f)
    print("saved", p.relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()

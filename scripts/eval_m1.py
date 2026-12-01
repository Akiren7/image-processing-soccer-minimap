"""Evaluate M1 (classical calibration, parts 1 + 2) on SN-GSR clips.

Per frame: pitch mask -> top-hat -> Canny -> Hough -> line matching -> H.
Metrics (the calibration is evaluated in isolation, with ground-truth player boxes):
  * completeness       share of frames where M1 returns a homography (score >= min_score)
  * player error (m)   annotated foot points projected with H vs annotated pitch positions
  * grid error (m)     pitch grid points visible in the image, mapped with the reference H
                       (fitted to the annotated lines) and with M1's H -> distance
  * success@2m         share of frames (with a reference H) that are accepted AND within 2 m
  * reference error    the same player error with the reference H (noise floor of the data)
Each frame also gets its view type (close / medium / wide) from the share of the pitch visible with the
reference H (configs/calibration.yaml eval.view_type_thresholds).
Errors are computed for the best homography of every frame, accepted or not, so that the
min_score sweep (completeness vs accuracy trade-off) can be computed from one run.
Writes results/tables/m1_calibration[_frames|_views|_sweep]_<split>[_tag].csv and overlays in results/debug/.

    python scripts/eval_m1.py                                   # validation development clips
    python scripts/eval_m1.py --split test --download --seqs SNGS-116 SNGS-128 ... --tag ...
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import pandas as pd

from soccer_minimap.calibration.m1 import run_m1
from soccer_minimap.config import REPO_ROOT, load_config
from soccer_minimap.datasets.soccernet_gsr import DEFAULT_ROOT, GSRSequence, download_sequence, gt_homography
from soccer_minimap.eval.calibration_metrics import (grid_error, player_error, summarize, sweep, view_type,
                                                     visible_fraction)
from soccer_minimap.io import imread, imwrite
from soccer_minimap.pitch import PitchTemplate, overlay_template_on_image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--seqs", nargs="+", default=["SNGS-022", "SNGS-040", "SNGS-087"])
    ap.add_argument("--hough-threshold", type=int, default=None, help="override m1.lines.hough_threshold")
    ap.add_argument("--no-circle", action="store_true", help="ablation: no centre-circle hypotheses")
    ap.add_argument("--no-prior", action="store_true", help="ablation: no camera prior")
    ap.add_argument("--min-score", type=float, default=None, help="override m1.matching.min_score")
    ap.add_argument("--every", type=int, default=25,
                    help="frames 1, 1+every, ... (the validation tables use 25; 1 = every frame on disk)")
    ap.add_argument("--download", action="store_true", help="fetch these frames from the remote zip first")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    full_cfg = load_config("calibration")
    cfg, thr = full_cfg["m1"], full_cfg["eval"]["view_type_thresholds"]
    if args.hough_threshold:
        cfg["lines"]["hough_threshold"] = args.hough_threshold
    if args.no_circle:
        cfg["matching"]["circle"]["enabled"] = False
    if args.no_prior:
        cfg["matching"]["camera_prior"]["enabled"] = False
    if args.min_score is not None:
        cfg["matching"]["min_score"] = args.min_score
    tpl = PitchTemplate()
    rows, frames_out = [], []
    for s in args.seqs:
        if args.download:
            download_sequence(s, args.split, frame_step=args.every, workers=16)
        seq = GSRSequence(DEFAULT_ROOT / args.split / s)
        todo = [f for f in seq.all_frames if (f.frame - 1) % args.every == 0 and f.image_path.exists()]
        if not todo:
            raise SystemExit(f"{args.split}/{s}: no frames on disk; run with --download")
        for i, f in enumerate(todo):
            img = imread(f.image_path)
            t0 = time.perf_counter()
            res = run_m1(img, cfg, tpl)
            ms = 1000 * (time.perf_counter() - t0)
            H_ref, _, _ = gt_homography(f, tpl)
            frac = visible_fraction(H_ref, f.width, f.height)
            rows.append({"clip": s, "frame": f.frame, "ok": res["H"] is not None, "status": res["status"],
                         "score": res["score"], "kind": res["kind"], "ellipse": res["ellipse"] is not None,
                         "n_lines": len(res["lines"]), "n_hypotheses": res["n_hypotheses"],
                         "n_plausible": res["n_plausible"],
                         "player_err_m": player_error(res["H_best"], f),
                         "grid_err_m": grid_error(res["H_best"], H_ref, f.width, f.height),
                         "ref_player_err_m": player_error(H_ref, f), "has_ref": H_ref is not None,
                         "visible_fraction": frac, "view": view_type(frac, thr), "ms": ms})
            if i % 10 == 5:
                view = img.copy()
                for name, pts in f.lines.items():
                    cv2.polylines(view, [np.round(pts).astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
                if res["H_best"] is not None:
                    view = overlay_template_on_image(view, res["H_best"], tpl,
                                                     color=(0, 0, 255) if res["H"] is not None else (255, 0, 0),
                                                     thickness=3)
                cv2.putText(view, f"{s} frame {f.frame}: {res['status']} ({res['kind']})  grid err "
                                  f"{rows[-1]['grid_err_m']:.2f} m", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                            (255, 255, 255), 3, cv2.LINE_AA)
                frames_out.append(cv2.resize(view, None, fx=0.33, fy=0.33))
        print(f"{s} done ({len(todo)} frames)")
    df = pd.DataFrame(rows)
    tag = f"_{args.tag}" if args.tag else ""
    out = REPO_ROOT / "results" / "tables"
    df.to_csv(out / f"m1_calibration_frames_{args.split}{tag}.csv", index=False)
    ms = cfg["matching"]["min_score"]
    per_clip = summarize(df, ms)
    per_clip.loc["mean over clips"] = per_clip.mean()
    per_clip.round(3).to_csv(out / f"m1_calibration_{args.split}{tag}.csv")
    by_view = summarize(df[df.view != "unknown"], ms, by="view")
    by_view.round(3).to_csv(out / f"m1_calibration_views_{args.split}{tag}.csv")
    sw = sweep(df)
    sw.round(3).to_csv(out / f"m1_calibration_sweep_{args.split}{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\nmin_score = {ms}\n" + per_clip.round(2).to_string())
    print("\nmin_score sweep (all clips):\n" + sw.round(3).to_string(index=False))
    print("\nstatus of rejected frames:\n" + df.loc[~df.ok, "status"].str.replace(r"\(.*\)", "", regex=True)
          .value_counts().to_string())
    rows_img = [np.hstack(frames_out[i:i + 3]) for i in range(0, len(frames_out) - len(frames_out) % 3, 3)]
    if rows_img:
        suffix = "" if args.split == "valid" else f"_{args.split}"
        imwrite(REPO_ROOT / "results" / "debug" / f"m1_part2_overlays{suffix}{tag}.jpg", np.vstack(rows_img))


if __name__ == "__main__":
    main()

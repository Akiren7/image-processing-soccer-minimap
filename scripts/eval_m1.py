"""Evaluate M1 (classical calibration, parts 1 + 2) on SN-GSR clips.

Per frame: pitch mask -> top-hat -> Canny -> Hough -> line matching -> H.
Metrics (the calibration is evaluated in isolation, with ground-truth player boxes):
  * completeness       share of frames where M1 returns a homography
  * player error (m)   annotated foot points projected with H vs annotated pitch positions
  * grid error (m)     pitch grid points visible in the image, mapped with the reference H
                       (fitted to the annotated lines) and with M1's H -> distance
  * reference error    the same player error with the reference H (noise floor of the data)
Writes results/tables/m1_calibration_<split>.csv and overlays in results/debug/.
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import pandas as pd

from soccer_minimap.calibration import classical_hough as ch
from soccer_minimap.calibration import pitch_mask as pm
from soccer_minimap.calibration.line_matching import estimate_homography
from soccer_minimap.config import REPO_ROOT, load_config
from soccer_minimap.datasets.soccernet_gsr import DEFAULT_ROOT, PEOPLE_ROLES, GSRSequence, gt_homography
from soccer_minimap.geometry import apply_homography
from soccer_minimap.io import imwrite
from soccer_minimap.pitch import PitchTemplate, overlay_template_on_image

GRID = np.array([(x, y) for x in np.arange(0, 105.1, 5) for y in np.arange(0, 68.1, 4)], float)


def player_error(H, frame):
    objs = [o for o in frame.objects if o.role in PEOPLE_ROLES and o.pitch_xy is not None]
    if H is None or not objs:
        return np.nan
    p = apply_homography(H, np.array([o.foot_px for o in objs]), ref=(frame.width / 2, frame.height - 1))
    e = np.linalg.norm(p - np.array([o.pitch_xy for o in objs]), axis=1)
    return float(np.nanmean(np.where(np.isfinite(e), e, np.nan))) if np.isfinite(e).any() else np.nan


def grid_error(H_pred, H_ref, w, h):
    if H_pred is None or H_ref is None:
        return np.nan
    img_pts, ok = apply_homography(np.linalg.inv(H_ref), GRID, return_valid=True)
    inside = ok & (img_pts[:, 0] >= 0) & (img_pts[:, 0] < w) & (img_pts[:, 1] >= 0) & (img_pts[:, 1] < h)
    if inside.sum() < 4:
        return np.nan
    p = apply_homography(H_pred, img_pts[inside], ref=(w / 2, h - 1))
    e = np.linalg.norm(p - GRID[inside], axis=1)
    return float(np.nanmean(e))


def run_m1(img, cfg, tpl):
    small, s = ch.resize_to_width(img, cfg["process_width"])
    mask = pm.pitch_mask(small, cfg["pitch_mask"])
    segs, steps = ch.detect_line_segments(small, mask, cfg["lines"], return_steps=True)
    res = estimate_homography(segs, steps["binary"], mask, cfg["matching"], tpl)
    if res["H"] is not None:
        res["H"] = res["H"] @ np.diag([s, s, 1.0])        # processing resolution -> full resolution
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--seqs", nargs="+", default=["SNGS-022", "SNGS-040", "SNGS-087"])
    ap.add_argument("--hough-threshold", type=int, default=None, help="override m1.lines.hough_threshold")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config("calibration")["m1"]
    if args.hough_threshold:
        cfg["lines"]["hough_threshold"] = args.hough_threshold
    tpl = PitchTemplate()
    rows, frames_out = [], []
    for s in args.seqs:
        seq = GSRSequence(DEFAULT_ROOT / args.split / s)
        for i in range(len(seq)):
            f, img = seq[i], seq.image(i)
            t0 = time.perf_counter()
            res = run_m1(img, cfg, tpl)
            ms = 1000 * (time.perf_counter() - t0)
            H_ref, _, _ = gt_homography(f, tpl)
            rows.append({"clip": s, "frame": f.frame, "ok": res["H"] is not None, "status": res["status"],
                         "player_err_m": player_error(res["H"], f), "grid_err_m": grid_error(res["H"], H_ref, f.width, f.height),
                         "ref_player_err_m": player_error(H_ref, f), "has_ref": H_ref is not None, "ms": ms})
            if i % 10 == 5:
                view = img.copy()
                for name, pts in f.lines.items():
                    cv2.polylines(view, [np.round(pts).astype(np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)
                if res["H"] is not None:
                    view = overlay_template_on_image(view, res["H"], tpl, color=(0, 0, 255), thickness=3)
                cv2.putText(view, f"{s} frame {f.frame}: {res['status']}  player err "
                                  f"{rows[-1]['player_err_m']:.2f} m", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                            (255, 255, 255), 3, cv2.LINE_AA)
                frames_out.append(cv2.resize(view, None, fx=0.33, fy=0.33))
        print(f"{s} done")
    df = pd.DataFrame(rows)
    tag = f"_{args.tag}" if args.tag else ""
    df.to_csv(REPO_ROOT / "results" / "tables" / f"m1_calibration_frames_{args.split}{tag}.csv", index=False)
    per_clip = df.groupby("clip").agg(completeness=("ok", "mean"), player_err_mean=("player_err_m", "mean"),
                                      player_err_median=("player_err_m", "median"), grid_err_mean=("grid_err_m", "mean"),
                                      grid_err_median=("grid_err_m", "median"), ref_player_err=("ref_player_err_m", "mean"),
                                      ms_per_frame=("ms", "mean"))
    per_clip.round(3).to_csv(REPO_ROOT / "results" / "tables" / f"m1_calibration_{args.split}{tag}.csv")
    pd.set_option("display.width", 200)
    print(per_clip.round(2).to_string())
    print("\nmean over clips:\n" + per_clip.mean().round(2).to_string())
    print("\nfailure reasons:\n" + df.loc[~df.ok, "status"].str.replace(r"\(.*\)", "", regex=True).value_counts().to_string())
    rows_img = [np.hstack(frames_out[i:i + 3]) for i in range(0, len(frames_out) - len(frames_out) % 3, 3)]
    if rows_img:
        imwrite(REPO_ROOT / "results" / "debug" / f"m1_part2_overlays{tag}.jpg", np.vstack(rows_img))


if __name__ == "__main__":
    main()

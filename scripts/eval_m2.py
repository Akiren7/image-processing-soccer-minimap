"""Evaluate M2 (learned keypoint calibration) exactly like M1, and build the M1 - M2 table (H1).

Same frames, same metrics as scripts/eval_m1.py (ground-truth player boxes, so only the
calibration is measured): completeness, player error, grid error, success@2m. Each frame is
also given a view type from the share of the pitch its reference homography shows
(close / medium / wide, thresholds in configs/calibration.yaml -> eval), so that H1
("M2 beats M1, most in close views") can be tested per view type.

M2 has no camera-plausibility filter of its own; --camera-prior applies M1's filter to M2's
homography too (both variants should be reported for a fair comparison).

Writes results/tables/m2_calibration_frames_<split>[_tag].csv and, if the M1 per-frame table
exists, results/tables/m1_vs_m2_<split>[_tag].csv (per view type and overall).

usage:
  python scripts/eval_m2.py --weights weights/keypoints_gsr_best.pt
  python scripts/eval_m2.py --weights weights/keypoints_gsr_best.pt --camera-prior --tag prior
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soccer_minimap.calibration.homography import plausible_camera  # noqa: E402
from soccer_minimap.calibration.keypoint_model import run_m2  # noqa: E402
from soccer_minimap.config import REPO_ROOT, load_config  # noqa: E402
from soccer_minimap.datasets.soccernet_gsr import DEFAULT_ROOT, GSRSequence, gt_homography  # noqa: E402
from soccer_minimap.eval.calibration_metrics import grid_error, player_error, view_type, visible_fraction  # noqa: E402
from soccer_minimap.geometry import apply_homography  # noqa: E402
from soccer_minimap.pitch import PitchTemplate  # noqa: E402


def summary_table(df: pd.DataFrame, method: str) -> pd.DataFrame:
    rows = []
    for vt, g in [("all", df), *[(v, df[df.view == v]) for v in ("close", "medium", "wide")]]:
        if len(g) == 0:
            continue
        ref = g[g.has_ref]
        ok_err = g.loc[g.ok, "player_err_m"]
        rows.append({"method": method, "view": vt, "frames": len(g), "completeness": g.ok.mean(),
                     "success_2m": float(((ref.grid_err_m < 2) & ref.ok).mean()) if len(ref) else np.nan,
                     "median_player_err_m": ok_err.median(), "mean_player_err_m": ok_err.mean(),
                     "median_grid_err_m": g.loc[g.ok, "grid_err_m"].median(), "ms": g.ms.mean()})
    return pd.DataFrame(rows)


def evaluate(model, seqs, split: str, every: int, camera_prior: bool, cfg: dict) -> pd.DataFrame:
    """Per-frame M2 results on frames 1, 1+every, ... of the clips (images on disk)."""
    from soccer_minimap.io import imread

    prior = cfg["m1"]["matching"]["camera_prior"]
    thr = cfg["eval"]["view_type_thresholds"]
    tpl = PitchTemplate()
    rows = []
    for s in seqs:
        seq = GSRSequence(DEFAULT_ROOT / split / s)
        for f in seq.all_frames:
            if (f.frame - 1) % every or not f.image_path.exists():
                continue
            img = imread(f.image_path)
            t0 = time.perf_counter()
            res = run_m2(model, img, cfg, tpl)
            H = res["H"]
            if H is not None and camera_prior:
                ref_pitch = np.append(apply_homography(H, np.array([[f.width / 2, f.height - 1.0]]))[0], 1.0)
                if not plausible_camera(np.linalg.inv(H)[None], (f.width, f.height), ref_pitch[None], prior)[0]:
                    H, res["status"] = None, "implausible camera"
            ms = 1000 * (time.perf_counter() - t0)
            H_ref, _, _ = gt_homography(f, tpl)
            frac = visible_fraction(H_ref, f.width, f.height)
            rows.append({"clip": s, "frame": f.frame, "ok": H is not None, "status": res["status"],
                         "n_inliers": res["n_inliers"], "player_err_m": player_error(H, f),
                         "grid_err_m": grid_error(H, H_ref, f.width, f.height), "has_ref": H_ref is not None,
                         "visible_fraction": frac, "view": view_type(frac, thr), "ms": ms})
        print(f"{s} done")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--seqs", nargs="+", default=["SNGS-022", "SNGS-040", "SNGS-087"])
    ap.add_argument("--every", type=int, default=25, help="frames 1, 1+every, ... (the M1 table uses 25)")
    ap.add_argument("--camera-prior", action="store_true", help="reject M2 homographies with an implausible camera")
    ap.add_argument("--m1-frames", default=None, help="M1 per-frame csv (default results/tables/m1_calibration_frames_<split>.csv)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from ultralytics import YOLO

    cfg = load_config("calibration")
    df = evaluate(YOLO(args.weights), args.seqs, args.split, args.every, args.camera_prior, cfg)
    tag = f"_{args.tag}" if args.tag else ""
    out = REPO_ROOT / "results" / "tables"
    df.to_csv(out / f"m2_calibration_frames_{args.split}{tag}.csv", index=False)
    tables = [summary_table(df, "M2" + (" + camera prior" if args.camera_prior else ""))]
    m1_path = Path(args.m1_frames) if args.m1_frames else out / f"m1_calibration_frames_{args.split}.csv"
    if m1_path.exists():
        m1 = pd.read_csv(m1_path)
        ms1 = cfg["m1"]["matching"]["min_score"]
        m1["ok"] = m1["score"] >= ms1
        m1.loc[~m1.ok, ["player_err_m", "grid_err_m"]] = np.nan     # M1 rows store the best H even if rejected
        m1 = m1.drop(columns=["visible_fraction", "view"], errors="ignore")   # newer M1 tables have them
        m1 = m1.merge(df[["clip", "frame", "visible_fraction", "view"]], on=["clip", "frame"], how="inner")
        tables.insert(0, summary_table(m1, "M1"))
    res = pd.concat(tables, ignore_index=True)
    res.round(3).to_csv(out / f"m1_vs_m2_{args.split}{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

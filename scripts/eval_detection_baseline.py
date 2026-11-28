"""Baseline player detection on SN-GSR clips + 'oracle' projection to the pitch.

For every frame:
  1. detect people and the ball with the COCO-pretrained YOLO (configs/detection.yaml);
  2. optionally drop detections whose foot point is off the pitch mask (M1, part 1);
  3. match detections to the annotated boxes (IoU >= 0.5) -> precision / recall / F1;
  4. project the foot points of matched detections to the pitch with an 'oracle'
     homography fitted on the annotated players (no calibration error) and compare
     with the ground-truth positions -> foot-point error in metres caused by detection.

Writes results/tables/detection_baseline_<split>.csv and, per clip, a figure
results/debug/oracle_minimap_<clip>.png (frame with boxes + minimap).
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import pandas as pd

from soccer_minimap.calibration import classical_hough as ch
from soccer_minimap.calibration import pitch_mask as pm
from soccer_minimap.config import REPO_ROOT, load_config
from soccer_minimap.datasets.soccernet_gsr import DEFAULT_ROOT, GSRSequence, fit_homography_from_players
from soccer_minimap.detection.yolo_detector import YoloDetector, draw_detections, filter_by_mask
from soccer_minimap.eval.detection_metrics import match_detections, prf
from soccer_minimap.geometry import apply_homography
from soccer_minimap.io import imwrite
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate

TEAM_BGR = {"left": (40, 40, 220), "right": (220, 120, 30), None: (0, 230, 230)}


def xyxy(o):
    x, y, w, h = o.bbox
    return [x, y, x + w, y + h]


def evaluate_frame(frame, img, detector, m1_cfg, det_cfg):
    eval_cfg, flt = det_cfg["eval"], det_cfg["filter"]
    small, _ = ch.resize_to_width(img, m1_cfg["process_width"])
    mask = cv2.resize(pm.pitch_mask(small, m1_cfg["pitch_mask"]), (img.shape[1], img.shape[0]),
                      interpolation=cv2.INTER_NEAREST)
    t0 = time.perf_counter()
    dets = detector(img)
    ms = 1000 * (time.perf_counter() - t0)

    gt_people = [o for o in frame.objects if o.role in eval_cfg["gt_person_roles"]]
    gt_other = [o for o in frame.objects if o.role == "other"]
    gt_ball = [o for o in frame.objects if o.role == "ball"]
    people_raw = [d for d in dets if d.label == "person"]
    # detections on annotated 'other' people (e.g. staff) are neither TP nor FP
    if gt_other and people_raw:
        ign = {d for d, _ in match_detections([d.bbox for d in people_raw], [d.score for d in people_raw],
                                               [xyxy(o) for o in gt_other], eval_cfg["iou_match"])}
        people_raw = [d for i, d in enumerate(people_raw) if i not in ign]
    people = filter_by_mask(people_raw, mask, flt["mask_dilate_px"]) if flt["use_pitch_mask"] else people_raw
    balls = [d for d in dets if d.label == "ball"]

    def count(ds, gts):
        pairs = match_detections([d.bbox for d in ds], [d.score for d in ds], [xyxy(o) for o in gts],
                                 eval_cfg["iou_match"])
        return pairs, len(pairs), len(ds), len(gts)

    pairs_raw, *c_raw = count(people_raw, gt_people)
    pairs, *c = count(people, gt_people)
    _, *c_ball = count(balls, gt_ball)

    H, _ = fit_homography_from_players(frame)
    foot_err, oracle_res = [], []
    if H is not None:
        ref = (img.shape[1] / 2, img.shape[0] - 1)
        for di, g in pairs:              # pairs hold indices: (detection, ground truth)
            d, o = people[di], gt_people[g]
            if o.pitch_xy is None:
                continue
            p_det = apply_homography(H, d.foot_px, ref=ref)[0]
            p_gt = apply_homography(H, o.foot_px, ref=ref)[0]
            if np.all(np.isfinite(p_det)):
                foot_err.append(np.linalg.norm(p_det - o.pitch_xy))
            if np.all(np.isfinite(p_gt)):
                oracle_res.append(np.linalg.norm(p_gt - o.pitch_xy))
    return {"raw": c_raw, "masked": c, "ball": c_ball, "foot_err": foot_err, "oracle_res": oracle_res,
            "ms": ms, "dets": dets, "people": people, "pairs": pairs, "gt_people": gt_people, "H": H}


def render(frame, img, r, tpl):
    vis = draw_detections(img, r["people"] + [d for d in r["dets"] if d.label == "ball"])
    dropped = [d for d in r["dets"] if d.label == "person" and d not in r["people"]]
    vis = draw_detections(vis, dropped, {"person": (0, 0, 255)})
    mm_r = MinimapRenderer(tpl, scale_px_per_m=img.shape[0] / 76, margin_m=4)
    gt = [o for o in r["gt_people"] if o.pitch_xy is not None]
    mm = mm_r.draw_points(mm_r.draw_pitch(), np.array([o.pitch_xy for o in gt]).reshape(-1, 2),
                          colors=[TEAM_BGR[o.team] for o in gt], radius=13)
    if r["H"] is not None and r["people"]:
        ref = (img.shape[1] / 2, img.shape[0] - 1)
        proj = apply_homography(r["H"], np.array([d.foot_px for d in r["people"]]), ref=ref)
        mm = mm_r.draw_points(mm, proj, colors=[(255, 255, 255)] * len(proj), radius=5)
    mm = cv2.resize(mm, (int(mm.shape[1] * img.shape[0] / mm.shape[0]), img.shape[0]))
    out = np.hstack([vis, mm])
    cv2.putText(out, f"frame {frame.frame}: yellow = detections, red = removed by pitch mask | minimap: "
                     f"coloured = ground truth (team), white = detected foot points (oracle H)",
                (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
    return cv2.resize(out, None, fx=0.5, fy=0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--seqs", nargs="+", default=["SNGS-022", "SNGS-040", "SNGS-087"])
    ap.add_argument("--weights", default=None,
                    help="fine-tuned detector (classes player/goalkeeper/referee/ball); people classes are "
                         "merged to 'person' so the numbers compare directly with the COCO baseline")
    ap.add_argument("--every", type=int, default=1, help="evaluate every k-th frame on disk")
    ap.add_argument("--tag", default=None, help="output name: results/tables/detection_<tag>_<split>.csv")
    args = ap.parse_args()

    det_cfg, m1_cfg = load_config("detection"), load_config("calibration")["m1"]
    if args.weights:
        det_cfg["detector"]["weights"] = args.weights
        det_cfg["detector"]["class_map"] = {"player": "person", "goalkeeper": "person", "referee": "person",
                                            "ball": "ball"}
    detector = YoloDetector.from_config(det_cfg)
    tpl = PitchTemplate()
    rows = []
    for s in args.seqs:
        seq = GSRSequence(DEFAULT_ROOT / args.split / s)
        acc = {"raw": np.zeros(3, int), "masked": np.zeros(3, int), "ball": np.zeros(3, int)}
        foot, oracle, ms = [], [], []
        idx = range(0, len(seq), args.every)
        for i in idx:
            img = seq.image(i)
            r = evaluate_frame(seq[i], img, detector, m1_cfg, det_cfg)
            for k in acc:
                acc[k] += r[k]
            foot += r["foot_err"]
            oracle += r["oracle_res"]
            ms.append(r["ms"])
            if i == len(seq) // 2 and not args.weights:
                imwrite(REPO_ROOT / "results" / "debug" / f"oracle_minimap_{s}.png", render(seq[i], img, r, tpl))
        raw, msk, ball = (prf(*acc[k]) for k in ("raw", "masked", "ball"))
        rows.append({"clip": s, "frames": len(idx), "gt_people": int(acc["masked"][2]),
                     "P_raw": raw["precision"], "R_raw": raw["recall"], "F1_raw": raw["f1"],
                     "P": msk["precision"], "R": msk["recall"], "F1": msk["f1"],
                     "ball_P": ball["precision"], "ball_R": ball["recall"],
                     "foot_err_mean_m": float(np.mean(foot)), "foot_err_median_m": float(np.median(foot)),
                     "oracle_residual_m": float(np.mean(oracle)), "ms_per_frame": float(np.mean(ms[1:]))})
        print(f"{s} done")
    df = pd.DataFrame(rows)
    num = df.drop(columns=["clip"])
    summary = pd.concat([num.mean().round(3).astype(str) + " ± " + num.std().round(3).astype(str)])
    tag = args.tag or ("finetuned" if args.weights else "baseline")
    out = REPO_ROOT / "results" / "tables" / f"detection_{tag}_{args.split}.csv"
    df.round(4).to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print("\nmean ± std over clips:\n" + summary.to_string())
    print(f"\nwrote {out.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

"""Stage 2 of the video pipeline: everything after per-frame calibration and detection.

Reads results/debug/video/<clip>/frames_<tag>.pkl (scripts/process_clip.py) and the clip's
SoccerNet-GSR labels, then
  1. H2: temporal smoothing of the M1 homographies (raw / hold last valid / EMA), also with
     calibration on every k-th frame only -> results/tables/h2_smoothing_<split>.csv
  2. tracks people with ByteTrack and projects their foot points with the smoothed H;
  3. T1 team assignment (shirt colour + k-means, track majority), evaluated against the GSR
     team labels, on detected boxes and on ground-truth boxes -> results/tables/teams_t1_<split>.csv
  4. ball: image track from the detections and from the ground-truth boxes, flight detection
     and ground-shadow correction -> results/tables/ball_tracking_<split>.csv
  5. heatmaps (team, coverage-normalised; ball; longest player track) and a summary figure
     -> results/debug/video/<clip>/summary_<tag>.png
  6. optionally the demo video (frame + overlay | live minimap + heatmap)
     -> results/videos/<clip>_<tag>.mp4 (never committed: SoccerNet licence)

usage: python scripts/analyze_clip.py SNGS-087 [--tag base] [--video]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soccer_minimap.calibration.smoothing import smooth_sequence  # noqa: E402
from soccer_minimap.config import REPO_ROOT, load_config  # noqa: E402
from soccer_minimap.datasets.soccernet_gsr import DEFAULT_ROOT, GSRSequence, gt_homography  # noqa: E402
from soccer_minimap.eval.calibration_metrics import grid_error  # noqa: E402
from soccer_minimap.geometry import apply_homography  # noqa: E402
from soccer_minimap.io import imread, imwrite  # noqa: E402
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate  # noqa: E402
from soccer_minimap.projection.heatmap import HeatmapAccumulator, PitchGrid, render_heatmap  # noqa: E402
from soccer_minimap.teams.hsv_kmeans import (colour_feature, fit_teams, map_to_reference, shirt_crop,  # noqa: E402
                                             track_majority)
from soccer_minimap.tracking.ball import ground_and_air, track_ball_image  # noqa: E402
from soccer_minimap.tracking.players import PlayerTracker  # noqa: E402
from soccer_minimap.video_pipeline import path_length, render_video  # noqa: E402

PERSON_IDS = (0, 1, 2, 3)   # person / player / goalkeeper / referee (scripts/process_clip.py LABELS)
REFEREE_ID = 3              # only the fine-tuned detector tells referees apart (teams.yaml -> t1.exclude_referees)
BALL_ID = 4
HS = load_config("pitch").get("heatmap", {"sigma_cells": 1.0})                  # heatmap style


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def update_table(path: Path, df: pd.DataFrame, clip: str, tag: str) -> None:
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old["clip"] == clip) & (old["tag"] == tag))]
        df = pd.concat([old, df], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)



def load_gt(seq: GSRSequence, numbers: list[int], cache: Path) -> dict:
    gt = {}
    if cache.exists():
        with open(cache, "rb") as f:
            gt = pickle.load(f)
        if all(n in gt for n in numbers):
            return gt
    by_no = {f.frame: f for f in seq.all_frames}
    tpl = PitchTemplate()
    for n in numbers:
        if n in gt:
            continue
        fr = by_no[n]
        H, rms, _ = gt_homography(fr, tpl)
        people = [(np.array([o.bbox[0], o.bbox[1], o.bbox[0] + o.bbox[2], o.bbox[1] + o.bbox[3]], float), o.role, o.team,
                   o.track_id, o.pitch_xy) for o in fr.objects if o.role in ("player", "goalkeeper", "referee")]
        balls = [np.array([o.bbox[0] + o.bbox[2] / 2, o.bbox[1] + o.bbox[3]], float) for o in fr.objects if o.role == "ball"]
        gt[n] = {"H": H, "people": people, "ball": balls[0] if balls else None}
    with open(cache, "wb") as f:
        pickle.dump(gt, f)
    return gt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--video-frames", type=int, default=None, help="render only the first N frames")
    args = ap.parse_args()

    d = REPO_ROOT / "results" / "debug" / "video" / args.clip
    with open(d / f"frames_{args.tag}.pkl", "rb") as f:
        run = pickle.load(f)
    split, fps, (W, Hh) = run["split"], run["fps"], run["size"]
    F = run["frames"]
    T = len(F)
    nums = [fr["frame"] for fr in F]
    seq = GSRSequence(DEFAULT_ROOT / split / args.clip)
    gt = load_gt(seq, nums, d / "gt.pkl")
    cal = load_config("calibration")
    smooth_cfg = cal["smoothing"]
    teams_cfg = load_config("teams")
    trk_cfg_all = load_config("tracking")
    trk_cfg = dict(trk_cfg_all["ball"])
    # detector-specific ball thresholds; older runs without the weights name: fine-tuned if its classes occur
    weights = run.get("weights") or ("detector_gsr_best.pt" if any(np.isin(fr["dets"][:, 5], (1, 2, 3)).any()
                                                                    for fr in F) else "yolo26s.pt")
    trk_cfg.update((trk_cfg.get("by_detector") or {}).get(Path(weights).name, {}))
    tables = REPO_ROOT / "results" / "tables"
    summary = {"clip": args.clip, "tag": args.tag, "frames": T, "weights": Path(weights).name}

    # ------------------------------------------------------------------ 1. H2 smoothing
    H_m1 = [fr["H"] for fr in F]
    H_gt = [gt[n]["H"] for n in nums]
    ms_m1 = float(np.mean([fr["ms_m1"] for fr in F]))
    rows = []
    H_use = None
    for every in (1, 5, 10, 25):
        for mode in ("raw", "hold", "ema0", "ema"):       # ema0: plain EMA (beta = 0), ema: alpha-beta
            kw = {**smooth_cfg, "beta": 0.0} if mode == "ema0" else smooth_cfg
            Hs, _ = smooth_sequence(H_m1, (W, Hh), "ema" if mode.startswith("ema") else mode, every, **kw)
            e = np.array([grid_error(h, g, W, Hh) if (h is not None and g is not None) else np.nan for h, g in zip(Hs, H_gt)])
            has_gt = np.array([g is not None for g in H_gt])
            ok = np.isfinite(e)
            rows.append({"clip": args.clip, "tag": args.tag, "every": every, "mode": mode,
                         "completeness": float(np.mean([h is not None for h in Hs])),
                         "success_2m": float(np.mean((e < 2)[has_gt])) if has_gt.any() else np.nan,
                         "median_err_m": float(np.nanmedian(e)) if ok.any() else np.nan,
                         "mean_err_m": float(np.nanmean(e)) if ok.any() else np.nan,
                         "p90_err_m": float(np.nanpercentile(e, 90)) if ok.any() else np.nan,
                         "frames_with_gt": int(has_gt.sum()), "calib_ms_per_frame": ms_m1 / every})
            if every == 1 and mode == "ema":
                H_use, err_ema = Hs, e
            if every == 1 and mode == "raw":
                err_raw = e
    h2 = pd.DataFrame(rows)
    update_table(tables / f"h2_smoothing_{split}.csv", h2, args.clip, args.tag)
    print(h2.round(3).to_string(index=False))

    # ------------------------------------------------------------------ 2. people: tracking + projection
    tracker = PlayerTracker(fps, **teams_cfg["tracker"])
    people = []          # per frame: dict(boxes, conf, ids, feet_pitch)
    for t, fr in enumerate(F):
        dets = fr["dets"]
        p = dets[np.isin(dets[:, 5], PERSON_IDS)]
        ids = tracker.update(p[:, :4], p[:, 4]) if len(p) else np.zeros(0, int)
        feet = np.column_stack([(p[:, 0] + p[:, 2]) / 2, p[:, 3]]) if len(p) else np.zeros((0, 2))
        pitch = apply_homography(H_use[t], feet, ref=(W / 2, Hh - 1)) if (H_use[t] is not None and len(p)) else np.full((len(p), 2), np.nan)
        people.append({"boxes": p[:, :4], "conf": p[:, 4], "ids": ids, "pitch": pitch, "cls": p[:, 5].astype(int)})

    # ------------------------------------------------------------------ 3. T1 teams
    c1 = teams_cfg["t1"]
    ref_id = REFEREE_ID if c1.get("exclude_referees", False) else None
    feats, owners = [], []           # owners: (t, j) for detected boxes
    gt_feats, gt_teams, gt_fit = [], [], []
    for t, fr in enumerate(F):
        img = imread(seq.dir / "img1" / f"{fr['frame']:06d}.jpg")
        for j, b in enumerate(people[t]["boxes"]):
            if b[3] - b[1] < c1["min_box_h"]:
                continue
            crop = shirt_crop(img, b, c1["shirt_y"], c1["shirt_x"])
            f = colour_feature(crop, c1["grass_low"], c1["grass_high"], c1["h_bins"], c1["s_bins"]) if crop is not None else None
            if f is not None:
                feats.append(f)
                owners.append((t, j))
        for b, role, team, _, _ in gt[nums[t]]["people"]:
            if role != "player" or team is None or b[3] - b[1] < c1["min_box_h"]:
                continue
            crop = shirt_crop(img, b, c1["shirt_y"], c1["shirt_x"])
            f = colour_feature(crop, c1["grass_low"], c1["grass_high"], c1["h_bins"], c1["s_bins"]) if crop is not None else None
            if f is not None:
                gt_feats.append(f)
                gt_teams.append(team)
                gt_fit.append(t % c1["fit_every"] == 0)
    feats = np.array(feats)
    # optionally, referees (fine-tuned detector) are left out of the 2-team clustering
    fit_idx = [i for i, (t, j) in enumerate(owners)
               if t % c1["fit_every"] == 0 and people[t]["cls"][j] != ref_id]
    km = fit_teams(feats[fit_idx])
    lab = km.predict(feats)
    for p in people:
        p["team_frame"] = [None] * len(p["boxes"])
    for (t, j), l in zip(owners, lab):
        if people[t]["cls"][j] != ref_id:
            people[t]["team_frame"][j] = int(l)
    all_ids = [i for p in people for i in p["ids"]]
    all_lab = [l for p in people for l in p["team_frame"]]
    maj = track_majority(all_ids, all_lab)
    # The frame's own colour label comes first; the track's majority only fills frames without one
    # (box too small, no shirt pixels). A track that switches between two players of different
    # teams (ByteTrack id switch) would otherwise carry one team onto the other player.
    for p in people:
        p["team"] = [None if c == ref_id else l if l is not None else maj.get(i)
                     for i, l, c in zip(p["ids"], p["team_frame"], p["cls"])]
    # evaluation against GSR team labels (players only, IoU >= 0.5)
    pred_f, pred_t, pred_m, ref = [], [], [], []
    for t in range(T):
        for b, role, team, _, _ in gt[nums[t]]["people"]:
            if role != "player" or team is None:
                continue
            ious = [iou(b, q) for q in people[t]["boxes"]]
            if ious and max(ious) >= 0.5:
                j = int(np.argmax(ious))
                pred_f.append(people[t]["team_frame"][j])
                pred_t.append(people[t]["team"][j])
                pred_m.append(maj.get(int(people[t]["ids"][j])))
                ref.append(team)
    mapping, acc_frame = map_to_reference(pred_f, ref)
    _, acc_track = map_to_reference(pred_t, ref)
    _, acc_major = map_to_reference(pred_m, ref)
    gt_feats = np.array(gt_feats)
    km_gt = fit_teams(gt_feats[np.array(gt_fit)])
    _, acc_gt = map_to_reference(list(km_gt.predict(gt_feats)), gt_teams)
    t1 = pd.DataFrame([{"clip": args.clip, "tag": args.tag, "acc_detected_frame": acc_frame,
                        "acc_detected_track_majority": acc_major, "acc_detected_used": acc_track,
                        "acc_gt_boxes": acc_gt, "matched_players": len(ref),
                        "tracks": len(maj)}])
    update_table(tables / f"teams_t1_{split}.csv", t1, args.clip, args.tag)
    print(t1.round(3).to_string(index=False))
    side_of = {k: v for k, v in mapping.items()}       # cluster -> "left" / "right"

    # ------------------------------------------------------------------ 4. ball
    det_balls = []
    for fr in F:
        b = fr["dets"][fr["dets"][:, 5] == BALL_ID]
        det_balls.append(np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3], b[:, 4]]) if len(b) else np.zeros((0, 3)))
    gt_ball = [gt[n]["ball"] for n in nums]
    gt_balls = [np.array([[*p, 1.0]]) if p is not None else np.zeros((0, 3)) for p in gt_ball]
    kt = {k: trk_cfg[k] for k in ("init_conf", "gate_px", "max_gap", "kalman_q", "kalman_r", "strong_conf")}
    ka = {k: trk_cfg[k] for k in ("air_speed_mps", "speed_half_window", "touch_radius_m", "pad_frames", "merge_gap_frames")}
    tr_det = track_ball_image(det_balls, **kt)
    tr_gt = track_ball_image(gt_balls, **kt)
    players_pitch = [p["pitch"][np.isfinite(p["pitch"]).all(1)] for p in people]
    ground_and_air(tr_det, H_use, players_pitch, fps, (W, Hh), **ka)
    gt_players_pitch = [np.array([o[4] for o in gt[n]["people"] if o[4] is not None]).reshape(-1, 2) for n in nums]
    ground_and_air(tr_gt, H_gt, gt_players_pitch, fps, (W, Hh), **ka)

    def near(track_xy, t, tol=20.0):
        return gt_ball[t] is not None and np.isfinite(track_xy[t]).all() and np.linalg.norm(track_xy[t] - gt_ball[t]) <= tol

    has_ball = np.array([g is not None for g in gt_ball])
    raw_hit = np.array([gt_ball[t] is not None and len(det_balls[t]) and
                        np.linalg.norm(det_balls[t][:, :2] - gt_ball[t], axis=1).min() <= 20 for t in range(T)])
    trk_hit = np.array([near(tr_det.xy_img, t) for t in range(T)])
    trk_known = np.isfinite(tr_det.xy_img).all(1)
    ball = pd.DataFrame([{"clip": args.clip, "tag": args.tag, "frames_with_gt_ball": int(has_ball.sum()),
                          "detection_recall_20px": float(raw_hit[has_ball].mean()),
                          "track_recall_20px": float(trk_hit[has_ball].mean()),
                          "track_precision_20px": float(trk_hit[trk_known & has_ball].mean()) if (trk_known & has_ball).any() else np.nan,
                          "flight_frames_share_gt_track": float(np.mean(tr_gt.in_air)),
                          "flight_frames_share_det_track": float(np.mean(tr_det.in_air))}])
    update_table(tables / f"ball_tracking_{split}.csv", ball, args.clip, args.tag)
    print(ball.round(3).to_string(index=False))

    # ------------------------------------------------------------------ 5. heatmaps + summary figure
    grid = PitchGrid(1.0)
    team_acc = {0: HeatmapAccumulator(grid), 1: HeatmapAccumulator(grid)}
    vis_frames = 0
    for t in range(T):
        if H_use[t] is None:
            continue
        vis = grid.visible(H_use[t], (W, Hh))
        vis_frames += 1
        for k in (0, 1):
            sel = np.array([tm == k for tm in people[t]["team"]], bool)
            team_acc[k].add(people[t]["pitch"][sel] if sel.any() else np.zeros((0, 2)), visible=vis)
    ball_acc = HeatmapAccumulator(grid)
    for t in range(T):
        if np.isfinite(tr_det.ground_xy[t]).all():
            ball_acc.add(tr_det.ground_xy[t][None])
    ids, counts = np.unique([i for p in people for i in p["ids"] if i >= 0], return_counts=True)
    longest = int(ids[counts.argmax()]) if len(ids) else None
    pl_acc = HeatmapAccumulator(grid)
    for p in people:
        sel = p["ids"] == longest
        if sel.any():
            pl_acc.add(p["pitch"][sel])
    # distance covered per track (tracks observed >= 5 s), compared with the GSR positions of the
    # ground-truth track each of our tracks follows
    dist_rows = []
    for tid, cnt in zip(ids, counts):
        if cnt < 5 * fps:
            continue
        ours, gt_ids, frames_t = [], [], []
        for t, p in enumerate(people):
            j = np.flatnonzero(p["ids"] == tid)
            if not len(j):
                continue
            j = j[0]
            ours.append(p["pitch"][j])
            frames_t.append(t)
            best = max(gt[nums[t]]["people"], key=lambda o: iou(o[0], p["boxes"][j]), default=None)
            if best is not None and iou(best[0], p["boxes"][j]) >= 0.5:
                gt_ids.append(best[3])
        if not gt_ids:
            continue
        gid = max(set(gt_ids), key=gt_ids.count)
        gt_pts = [next((o[4] for o in gt[nums[t]]["people"] if o[3] == gid and o[4] is not None), (np.nan, np.nan))
                  for t in frames_t]
        team = people[frames_t[0]]["team"][int(np.flatnonzero(people[frames_t[0]]["ids"] == tid)[0])]
        dk = trk_cfg_all["distance"]
        d_ours = path_length(np.array(ours), fps, dk["window_frames"], dk["step_frames"], dk["vmax_mps"])
        d_gt = path_length(np.array(gt_pts, float), fps, dk["window_frames"], dk["step_frames"], dk["vmax_mps"])
        dist_rows.append({"clip": args.clip, "tag": args.tag, "track": int(tid), "team": side_of.get(team, "?"),
                          "observed_s": cnt / fps, "distance_m": d_ours, "gt_distance_m": d_gt,
                          "error_pct": 100 * (d_ours - d_gt) / d_gt if d_gt and np.isfinite(d_gt) else np.nan})
    dist = pd.DataFrame(dist_rows)
    if len(dist):
        update_table(tables / f"player_distance_{split}.csv", dist, args.clip, args.tag)
        print(dist.round(2).to_string(index=False))
        summary["distance_median_abs_error_pct"] = float(dist.error_pct.abs().median())
    summary.update(h2={r["mode"]: r for r in rows if r["every"] == 1}, t1=t1.iloc[0].to_dict(), ball=ball.iloc[0].to_dict(),
                   longest_track_s=float(counts.max() / fps) if len(ids) else 0.0, frames_with_h=vis_frames)
    with open(d / f"summary_{args.tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=lambda o: None if o is None else (float(o) if np.isscalar(o) else str(o)))
    renderer = MinimapRenderer.from_config(PitchTemplate(), load_config("pitch"))
    summary_figure(d / f"summary_{args.tag}.png", args.clip, renderer, team_acc, side_of, ball_acc, tr_det, tr_gt,
                   pl_acc, longest, counts.max() / fps if len(ids) else 0, err_raw, err_ema, fps)

    # ------------------------------------------------------------------ 6. video
    if args.video:
        out = REPO_ROOT / "results" / "videos" / f"{args.clip}_{args.tag}.mp4"
        frames = (imread(seq.dir / "img1" / f"{fr['frame']:06d}.jpg") for fr in F)
        final = render_video(out, frames, H_use, people, tr_det, renderer, grid, side_of, fps, (W, Hh), seq.name, HS,
                             frame_numbers=[fr["frame"] for fr in F], max_frames=args.video_frames)
        imwrite(d / f"final_heatmaps_{args.tag}.png", final)
        n = len(F) if args.video_frames is None else min(args.video_frames, len(F))
        print("video:", out.relative_to(REPO_ROOT).as_posix(), f"({n} frames + 4 s final heatmaps)")


def summary_figure(path, clip, renderer, team_acc, side_of, ball_acc, tr_det, tr_gt, pl_acc, longest, longest_s,
                   err_raw, err_ema, fps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 3, figsize=(19, 8.6))
    for k, a in zip((0, 1), ax[0, :2]):
        a.imshow(render_heatmap(team_acc[k].density(HS["sigma_cells"]), renderer, HS)[:, :, ::-1])
        a.set_title(f"team {'A' if k == 0 else 'B'} ({side_of.get(k, '?')} in GSR) - players per cell while in view\n(grey: never in view)")
    a = ax[0, 2]
    a.imshow(render_heatmap(ball_acc.time_map(fps, HS["sigma_cells"]), renderer, HS)[:, :, ::-1])
    pr = renderer.to_px(np.nan_to_num(tr_det.xy_pitch, nan=-100))
    pg = renderer.to_px(np.nan_to_num(tr_det.ground_xy, nan=-100))
    ok = np.isfinite(tr_det.xy_pitch).all(1)
    a.scatter(pr[ok & tr_det.in_air, 0], pr[ok & tr_det.in_air, 1], s=6, c="#eb6834", label="raw projection in flight")
    okg = np.isfinite(tr_det.ground_xy).all(1)
    a.plot(pg[okg, 0], pg[okg, 1], "-", c="#1a1a1a", lw=0.8, label="corrected ground track")
    a.set_xlim(0, renderer.size[0]); a.set_ylim(renderer.size[1], 0)
    a.legend(loc="lower left", fontsize=8)
    a.set_title(f"ball (detector + tracker): time per cell, {tr_det.in_air.mean():.0%} of frames flagged in flight")
    a = ax[1, 0]
    a.imshow(render_heatmap(pl_acc.time_map(fps, HS["sigma_cells"]), renderer, HS)[:, :, ::-1])
    a.set_title(f"longest player track (id {longest}): observed {longest_s:.1f} s")
    a = ax[1, 1]
    t = np.arange(len(err_raw)) / fps
    a.plot(t, err_raw, ".", ms=3, c="#a9a8a2", label="M1 per frame (raw)")
    a.plot(t, err_ema, "-", lw=1.2, c="#2a78d6", label="smoothed (EMA + hold)")
    a.set_yscale("log"); a.set_xlabel("time (s)"); a.set_ylabel("grid error (m)")
    a.axhline(2, c="#eb6834", lw=0.8, ls="--")
    a.legend(); a.set_title("homography error over the clip")
    a = ax[1, 2]
    tt = np.arange(len(tr_gt.speed_mps)) / fps
    a.plot(tt, tr_gt.speed_mps, lw=1, c="#2a78d6", label="GT ball boxes")
    a.plot(tt, tr_det.speed_mps, lw=1, c="#a9a8a2", label="detector")
    a.fill_between(tt, 0, 1, where=tr_gt.in_air, transform=a.get_xaxis_transform(), color="#eb6834", alpha=0.2, label="flagged flight (GT boxes)")
    a.axhline(30, c="#eb6834", lw=0.8, ls="--")
    a.set_ylim(0, 80); a.set_xlabel("time (s)"); a.set_ylabel("projected ball speed (m/s)")
    a.legend(fontsize=8); a.set_title("ball: projected speed and flight flags")
    for a in (*ax[0], ax[1, 0]):
        a.axis("off")
    fig.suptitle(f"{clip}: video pipeline summary (M1 + off-the-shelf detector)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
    print("summary figure:", Path(path).relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()

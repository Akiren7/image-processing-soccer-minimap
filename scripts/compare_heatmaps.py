"""Heatmap from our pipeline against the same heatmap from the SoccerNet-GSR ground truth.

Both are "all people" heatmaps (players, goalkeepers, referees), coverage-normalised the same
way (people counted per cell / frames the cell was in view), on the same 1 m grid:
  ours: detected boxes (frames_<tag>.pkl, scripts/process_clip.py), foot points mapped with
        the smoothed M1 homography (alpha-beta, calibration on every frame); coverage from it;
  GSR:  the labelled pitch positions of every person; coverage from the reference homography.
Reports the Pearson correlation and the mean absolute difference over cells seen by both, and
writes a side-by-side figure.

usage: python scripts/compare_heatmaps.py SNGS-087 [SNGS-022 ...] [--tag ft] [--figure SNGS-087]
  -> results/tables/heatmap_vs_gt.csv, results/figures/heatmap_vs_gt_<clip>.png (not committed for
     SoccerNet frames, but this figure holds no image content)
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soccer_minimap.calibration.smoothing import smooth_sequence  # noqa: E402
from soccer_minimap.config import REPO_ROOT, load_config  # noqa: E402
from soccer_minimap.geometry import apply_homography  # noqa: E402
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate  # noqa: E402
from soccer_minimap.projection.heatmap import HeatmapAccumulator, PitchGrid, render_heatmap  # noqa: E402

PERSON_IDS = (0, 1, 2, 3)
HS = load_config("pitch").get("heatmap", {"sigma_cells": 1.0})


def on_pitch(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float).reshape(-1, 2)
    ok = np.isfinite(p).all(1) & (p[:, 0] >= 0) & (p[:, 0] < 105) & (p[:, 1] >= 0) & (p[:, 1] < 68)
    return p[ok]


def clip_maps(clip: str, tag: str):
    d = REPO_ROOT / "results" / "debug" / "video" / clip
    with open(d / f"frames_{tag}.pkl", "rb") as f:
        run = pickle.load(f)
    with open(d / "gt.pkl", "rb") as f:
        gt = pickle.load(f)
    W, Hh = run["size"]
    F = run["frames"]
    Hs, _ = smooth_sequence([fr["H"] for fr in F], (W, Hh), "ema", 1, **load_config("calibration")["smoothing"])
    grid = PitchGrid(1.0)
    ours, ref = HeatmapAccumulator(grid), HeatmapAccumulator(grid)
    for fr, H in zip(F, Hs):
        if H is not None:
            p = fr["dets"][np.isin(fr["dets"][:, 5], PERSON_IDS)]
            feet = np.column_stack([(p[:, 0] + p[:, 2]) / 2, p[:, 3]])
            pts = apply_homography(H, feet, ref=(W / 2, Hh - 1)) if len(p) else np.zeros((0, 2))
            ours.add(on_pitch(pts), visible=grid.visible(H, (W, Hh)))
        g = gt.get(fr["frame"])
        if g is not None and g["H"] is not None:
            pts = [xy for *_, xy in g["people"] if xy is not None]
            ref.add(on_pitch(np.array(pts) if pts else np.zeros((0, 2))), visible=grid.visible(g["H"], (W, Hh)))
    return ours, ref, len(F)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--tag", default="ft")
    ap.add_argument("--figure", default=None, help="clip to draw (default: the first)")
    args = ap.parse_args()
    s = HS.get("sigma_cells", 1.0)
    rows, maps = [], {}
    for clip in args.clips:
        ours, ref, n = clip_maps(clip, args.tag)
        a, b = ours.density(s), ref.density(s)
        both = np.isfinite(a) & np.isfinite(b)
        r = float(np.corrcoef(a[both], b[both])[0, 1])
        mad = float(np.mean(np.abs(a[both] - b[both])))
        rows.append({"clip": clip, "tag": args.tag, "frames": n, "cells_seen_by_both": int(both.sum()),
                     "pearson_r": r, "mean_abs_diff": mad, "mean_density_gt": float(np.mean(b[both])),
                     "coverage_cells_ours": int(np.isfinite(a).sum()), "coverage_cells_gt": int(np.isfinite(b).sum())})
        maps[clip] = (a, b)
        print(f"{clip}: r = {r:.2f}, mean |diff| = {mad:.4f} (GT mean {np.mean(b[both]):.4f}) over {both.sum()} cells")
    df = pd.DataFrame(rows)
    out = REPO_ROOT / "results" / "tables" / "heatmap_vs_gt.csv"
    df.to_csv(out, index=False)
    print(df.round(3).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clip = args.figure or args.clips[0]
    a, b = maps[clip]
    vals = np.concatenate([a[np.isfinite(a)], b[np.isfinite(b)]])
    vmax = float(np.percentile(vals[vals > 0], HS.get("vmax_percentile", 99)))
    renderer = MinimapRenderer.from_config(PitchTemplate(), load_config("pitch"))
    row = df[df["clip"] == clip].iloc[0]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.9), dpi=150)
    for k, (m, t) in enumerate([(b, "SoccerNet-GSR ground truth (labelled positions)"),
                                (a, "ours (detections + M1 homography, smoothed)")]):
        ax[k].imshow(render_heatmap(m, renderer, HS, vmax=vmax)[:, :, ::-1])
        ax[k].set_title(t, fontsize=11)
        ax[k].axis("off")
    fig.suptitle(f"{clip}, all people, 30 s: Pearson r = {row.pearson_r:.2f} over {row.cells_seen_by_both} cells seen by both "
                 f"(grey: never in view; same colour scale)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fpath = REPO_ROOT / "results" / "figures" / f"heatmap_vs_gt_{clip}.png"
    fig.savefig(fpath)
    print("figure:", fpath.relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()

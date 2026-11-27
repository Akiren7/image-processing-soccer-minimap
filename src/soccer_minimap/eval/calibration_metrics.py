"""Calibration metrics in metres (used by scripts/eval_m1.py and the notebooks).

* player error   annotated foot points projected with H vs annotated pitch positions (SN-GSR)
* grid error     pitch grid points visible in the image, mapped with a reference H and with
                 the estimated H -> mean distance on the pitch
* summarize      per-clip table for an acceptance threshold on the matching score
* sweep          completeness vs accuracy for a range of thresholds
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..datasets.soccernet_gsr import PEOPLE_ROLES
from ..geometry import apply_homography

GRID = np.array([(x, y) for x in np.arange(0, 105.1, 5) for y in np.arange(0, 68.1, 4)], float)


def player_error(H, frame) -> float:
    """Mean distance (m) between the projected foot points of the annotated people and their
    annotated pitch positions; NaN without H or annotations."""
    objs = [o for o in frame.objects if o.role in PEOPLE_ROLES and o.pitch_xy is not None]
    if H is None or not objs:
        return np.nan
    p = apply_homography(H, np.array([o.foot_px for o in objs]), ref=(frame.width / 2, frame.height - 1))
    e = np.linalg.norm(p - np.array([o.pitch_xy for o in objs]), axis=1)
    return float(np.nanmean(np.where(np.isfinite(e), e, np.nan))) if np.isfinite(e).any() else np.nan


def grid_error(H_pred, H_ref, w: int, h: int) -> float:
    """Mean distance (m) on the pitch between grid points mapped with H_ref and H_pred. Only
    grid points that H_ref shows inside the w x h image are used; NaN if fewer than 4."""
    if H_pred is None or H_ref is None:
        return np.nan
    img_pts, ok = apply_homography(np.linalg.inv(H_ref), GRID, return_valid=True)
    inside = ok & (img_pts[:, 0] >= 0) & (img_pts[:, 0] < w) & (img_pts[:, 1] >= 0) & (img_pts[:, 1] < h)
    if inside.sum() < 4:
        return np.nan
    p = apply_homography(H_pred, img_pts[inside], ref=(w / 2, h - 1))
    e = np.linalg.norm(p - GRID[inside], axis=1)
    return float(np.nanmean(e))


def summarize(df: pd.DataFrame, min_score: float, by: str | None = "clip") -> pd.DataFrame:
    """Per-clip table for an acceptance threshold. df: one row per frame with columns clip,
    score, player_err_m, grid_err_m (of the best H, accepted or not), ref_player_err_m,
    has_ref, ms. Errors are averaged over accepted frames only."""
    d = df.copy()
    d["ok"] = d["score"] >= min_score
    for c in ("player_err_m", "grid_err_m"):
        d[c] = d[c].where(d["ok"])
    d["succ2"] = d["ok"] & (d["grid_err_m"] < 2)
    d["wrong5"] = d["ok"] & (d["grid_err_m"] > 5)
    g = d.groupby(by) if by else d.assign(_all="all").groupby("_all")

    def agg(x):
        acc = x.ok & x.has_ref
        return pd.Series({
            "frames": len(x), "completeness": x["ok"].mean(),
            "success_2m": x.loc[x.has_ref, "succ2"].mean(),
            "wrong_5m_of_accepted": x.loc[acc, "wrong5"].mean() if acc.any() else np.nan,
            "player_err_mean": x["player_err_m"].mean(), "player_err_median": x["player_err_m"].median(),
            "grid_err_mean": x["grid_err_m"].mean(), "grid_err_median": x["grid_err_m"].median(),
            "ref_player_err": x["ref_player_err_m"].mean(), "ms_per_frame": x["ms"].mean()})
    return g.apply(agg, include_groups=False)


def sweep(df: pd.DataFrame, thresholds=range(0, 100, 5)) -> pd.DataFrame:
    """Completeness vs accuracy over all frames for a range of min_score thresholds."""
    cols = ["completeness", "success_2m", "wrong_5m_of_accepted", "grid_err_mean", "grid_err_median",
            "player_err_mean", "player_err_median"]
    return pd.DataFrame([{"min_score": t, **summarize(df, t, by=None).iloc[0][cols].to_dict()} for t in thresholds])


_PITCH_CELLS = np.array([(x + 0.5, y + 0.5) for x in range(105) for y in range(68)], float)


def visible_fraction(H_ref, w: int, h: int) -> float:
    """Share of the pitch area (1 m cells) that the reference homography shows inside the image.
    Used to group frames into view types (close / medium / wide)."""
    if H_ref is None:
        return np.nan
    ref_pitch = apply_homography(H_ref, np.array([[w / 2, h - 1.0]]))[0]
    px, ok = apply_homography(np.linalg.inv(H_ref), _PITCH_CELLS, return_valid=True, ref=ref_pitch)
    ok &= (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    return float(ok.mean())


def view_type(fraction: float, thresholds=(0.12, 0.30)) -> str:
    """close < thresholds[0] <= medium < thresholds[1] <= wide (configs/calibration.yaml eval)."""
    if not np.isfinite(fraction):
        return "unknown"
    return "close" if fraction < thresholds[0] else ("medium" if fraction < thresholds[1] else "wide")

"""Validation of the tabletop demo against a ruler, without any manual timing.

Recording protocol (scripts/tabletop_validate.py, notebook 05):
- **positions:** the ball lies still for about 2 s at each of a few points whose paper coordinates were
  measured with a ruler (mm from the left goal line and from the near touchline, the ruler side);
- **rolls:** the ball lies still at one mark, is pushed with a pencil and is stopped at a second mark a
  measured distance away.

Still periods are found from the tracked ball positions (pitch metres) and the real frame times; the
motion between two consecutive still periods is a roll. Measured positions are matched to still periods
with the Hungarian algorithm, so extra still periods (the ball waiting before the first point) do not
need to be removed by hand.
"""
from __future__ import annotations

import numpy as np


def paper_to_pitch(points_mm, scale: float) -> np.ndarray:
    """(x mm from the left goal line, y mm from the near touchline) on the print -> pitch metres
    (origin top-left, y pointing away from the camera side: the near touchline is y = 68)."""
    p = np.asarray(points_mm, float).reshape(-1, 2) * scale / 1000.0
    return np.column_stack([p[:, 0], 68.0 - p[:, 1]])


def pitch_to_paper(xy, scale: float) -> np.ndarray:
    p = np.asarray(xy, float).reshape(-1, 2)
    return np.column_stack([p[:, 0], 68.0 - p[:, 1]]) * 1000.0 / scale


def still_segments(t, xy, radius: float, min_duration: float = 1.0, max_gap: float = 0.6) -> list[dict]:
    """Periods in which the ball stays within `radius` (pitch m) of the period's median position for
    at least `min_duration` s. xy: (n, 2) with NaN rows where no ball was measured; a gap longer than
    `max_gap` s ends a period. Returns dicts with start / end frame, t0 / t1, median xy, frames, spread
    (median distance to the median, m)."""
    t = np.asarray(t, float)
    xy = np.asarray(xy, float).reshape(-1, 2)
    ok = np.isfinite(xy).all(axis=1)
    n, i, segs = len(t), 0, []
    while i < n:
        if not ok[i]:
            i += 1
            continue
        members, anchor, k = [i], xy[i], i + 1
        while k < n:
            if t[k] - t[members[-1]] > max_gap:
                break
            if ok[k]:
                if np.linalg.norm(xy[k] - anchor) > radius:
                    break
                members.append(k)
                anchor = np.median(xy[members], axis=0)
            k += 1
        last = members[-1]
        if t[last] - t[i] >= min_duration:
            pts = xy[members]
            segs.append({"start": i, "end": last, "t0": float(t[i]), "t1": float(t[last]),
                         "xy": np.median(pts, axis=0), "frames": len(members),
                         "spread": float(np.median(np.linalg.norm(pts - np.median(pts, axis=0), axis=1)))})
            i = last + 1
        else:
            i += 1
    # one outlier frame (a shadow, a finger) splits a still period in two: merge neighbours at the
    # same place that are close in time
    merged: list[dict] = []
    for s in segs:
        p = merged[-1] if merged else None
        if p is not None and np.linalg.norm(s["xy"] - p["xy"]) <= radius and s["t0"] - p["t1"] <= 2 * max_gap:
            w = p["frames"] + s["frames"]
            p.update(end=s["end"], t1=s["t1"], xy=(p["xy"] * p["frames"] + s["xy"] * s["frames"]) / w, frames=w,
                     spread=max(p["spread"], s["spread"]))
        else:
            merged.append(dict(s))
    return merged


def match_points(segs: list[dict], truth_xy) -> list[dict]:
    """Hungarian matching of measured points (pitch m) to still periods; one row per measured point
    with the matched period (or None when there are fewer periods than points) and the error (m)."""
    from scipy.optimize import linear_sum_assignment

    truth = np.asarray(truth_xy, float).reshape(-1, 2)
    if not segs or not len(truth):
        return [{"point": i, "segment": None, "error": np.nan} for i in range(len(truth))]
    est = np.array([s["xy"] for s in segs])
    cost = np.linalg.norm(truth[:, None, :] - est[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    out = {r: {"point": int(r), "segment": int(c), "error": float(cost[r, c])} for r, c in zip(rows, cols)}
    return [out.get(i, {"point": i, "segment": None, "error": np.nan}) for i in range(len(truth))]


def rolls(segs: list[dict], t, speed=None) -> list[dict]:
    """The motion between consecutive still periods: displacement (m), duration (s), mean speed
    (displacement / duration, m/s) and, if the filter speed per frame is given, its median and
    maximum while the ball moved."""
    t = np.asarray(t, float)
    out = []
    for a, b in zip(segs[:-1], segs[1:]):
        d = float(np.linalg.norm(b["xy"] - a["xy"]))
        dur = b["t0"] - a["t1"]
        row = {"from": a["end"], "to": b["start"], "displacement": d, "duration": dur,
               "mean_speed": d / dur if dur > 0 else np.nan}
        if speed is not None:
            v = np.asarray(speed, float)[a["end"]:b["start"] + 1]
            v = v[np.isfinite(v)]
            row["filter_speed_median"] = float(np.median(v)) if len(v) else np.nan
            row["filter_speed_max"] = float(np.max(v)) if len(v) else np.nan
        out.append(row)
    return out

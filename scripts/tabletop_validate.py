"""Check a tabletop recording against a ruler: ball positions at measured points and rolls.

Record with the live demo (key v), then:

  python scripts/tabletop_validate.py results/videos/tabletop_rec_<time>.mp4 --points "100,50; 262,170; 400,250"
  python scripts/tabletop_validate.py results/videos/tabletop_rec_<time>.mp4 --roll-mm 300

--points: paper mm of each point, x from the LEFT goal line, y from the NEAR touchline (ruler side),
          in any order; the ball should lie still about 2 s at each.
--roll-mm: ruler distance between the two marks of a roll (ball still at mark 1, pushed with a pencil,
          stopped at mark 2). Every motion between two still periods is reported.
No timing is needed: still periods are found from the tracked positions and the frame times that the
recording wrote next to the video (tabletop_rec_<time>_times.csv). Results go to
results/tables/tabletop_validation_<recording>.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soccer_minimap import video_pipeline as vp  # noqa: E402
from soccer_minimap.config import REPO_ROOT, load_config, merge_config  # noqa: E402
from soccer_minimap.live.tabletop import TabletopSession, load_live_config  # noqa: E402
from soccer_minimap.live.tabletop_view import calibrate  # noqa: E402
from soccer_minimap.live.validation import (match_points, paper_to_pitch, pitch_to_paper, rolls,  # noqa: E402
                                            still_segments)
from soccer_minimap.photo_demo import m1_config  # noqa: E402
from soccer_minimap.pitch import PitchTemplate  # noqa: E402


def parse_points(text: str | None) -> np.ndarray:
    if not text:
        return np.zeros((0, 2))
    return np.array([[float(v) for v in p.split(",")] for p in text.replace(" ", "").split(";") if p])


def track(video: Path, scale: float, colors=None, ball_color=None, calib_frames: int = 7, bw: bool = False,
          fps_if_no_times: float = 12.0):
    """Calibrate on the first frames and track the ball through the whole recording. Returns
    (t, xy (n, 2) pitch m with NaN where no ball blob was measured, filter speed m/s, calibration)."""
    tab = load_config("tabletop")
    live = load_live_config(tab, colors, ball_color)
    live["line_width_mm"] = next((p["line_width_mm"] for p in tab["print"]["presets"].values()
                                  if float(p["scale"]) == float(scale)), 3.0)
    cfg_m1, _ = m1_config("tabletop")
    if bw:
        cfg_m1 = merge_config(cfg_m1, tab.get("m1_bw"))
    info = vp.probe(video)
    frames = list(vp.read_frames(video, fps=info["fps"], width=1280))
    tf = video.with_name(video.stem + "_times.csv")
    if tf.exists():
        t = np.loadtxt(tf, delimiter=",", skiprows=1, ndmin=2)[:, 1][:len(frames)]
    else:
        print(f"no {tf.name}: {fps_if_no_times:g} fps assumed (speeds approximate)")
        t = np.arange(len(frames)) / fps_if_no_times
    res = calibrate(frames[:calib_frames], cfg_m1, PitchTemplate())
    if res is None:
        raise SystemExit("calibration failed: the whole print must be visible (camera 45-60 degrees, ruler side)")
    sess = TabletopSession(res["H"], frames[0].shape[1::-1], live, scale)
    xy = np.full((len(frames), 2), np.nan)
    speed = np.full(len(frames), np.nan)
    for i, (f, ti) in enumerate(zip(frames, t)):
        st = sess.step(f, float(ti))
        if st.ball_measured and st.ball is not None:
            xy[i] = st.ball
        if st.ball_speed is not None:
            speed[i] = st.ball_speed
    return t, xy, speed, res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--points", default=None, help='measured points, paper mm: "x,y; x,y; ..."')
    ap.add_argument("--roll-mm", type=float, default=None, help="ruler distance between the roll marks (mm)")
    ap.add_argument("--scale", type=float, default=None, help="print scale 1:N (default configs/tabletop.yaml)")
    ap.add_argument("--colors", default=None, help="colour override yaml (default configs/tabletop_colors.yaml)")
    ap.add_argument("--ball-color", choices=["orange", "white"], default=None)
    ap.add_argument("--bw", action="store_true")
    ap.add_argument("--still-mm", type=float, default=5.0, help="a still ball stays within this radius (paper mm)")
    ap.add_argument("--min-still-s", type=float, default=1.0)
    args = ap.parse_args()

    video = Path(args.video)
    scale = args.scale or load_config("tabletop")["scale"]
    mm2m = scale / 1000.0
    t, xy, speed, res = track(video, scale, args.colors, args.ball_color, bw=args.bw)
    print(f"{video.name}: {len(t)} frames, {t[-1]:.1f} s; calibration score {res['score']:.0f} ({res['support']}); "
          f"ball measured in {np.isfinite(xy).all(1).mean():.0%} of frames")

    segs = still_segments(t, xy, radius=args.still_mm * mm2m, min_duration=args.min_still_s)
    print(f"\n{len(segs)} still periods (ball within {args.still_mm:g} mm for >= {args.min_still_s:g} s):")
    paper = pitch_to_paper(np.array([s["xy"] for s in segs]), scale) if segs else np.zeros((0, 2))
    for k, (s, p) in enumerate(zip(segs, paper)):
        print(f"  #{k}: {s['t0']:6.1f}-{s['t1']:6.1f} s  at x {p[0]:6.1f} mm, y {p[1]:6.1f} mm  "
              f"(spread {s['spread'] / mm2m:.1f} mm)")
    rows = []
    truth = parse_points(args.points)
    if len(truth):
        print("\nmeasured points vs estimate (paper mm):")
        for m in match_points(segs, paper_to_pitch(truth, scale)):
            x, y = truth[m["point"]]
            if m["segment"] is None:
                print(f"  ({x:.0f}, {y:.0f}): no still period left to match")
                continue
            ex, ey = paper[m["segment"]]
            e = m["error"] / mm2m
            print(f"  ({x:.0f}, {y:.0f}) -> ({ex:.1f}, {ey:.1f})  error {e:.1f} mm = {m['error']:.2f} pitch m")
            rows.append({"kind": "point", "truth_x_mm": x, "truth_y_mm": y, "est_x_mm": ex, "est_y_mm": ey,
                         "error_mm": e})
        errs = [r["error_mm"] for r in rows]
        if errs:
            print(f"  median error {np.median(errs):.1f} mm, max {np.max(errs):.1f} mm")
    rr = rolls(segs, t, speed)
    if rr:
        print("\nrolls (motion between consecutive still periods):")
        for r in rr:
            d_mm = r["displacement"] / mm2m
            v = r["mean_speed"] / mm2m / 10                    # paper cm/s
            vf = r["filter_speed_median"] / mm2m / 10
            line = (f"  {d_mm:6.1f} mm in {r['duration']:.2f} s -> mean {v:5.1f} cm/s on paper "
                    f"({r['mean_speed'] * 3.6:.0f} km/h real-pitch scale); filter median {vf:5.1f} cm/s")
            row = {"kind": "roll", "displacement_mm": d_mm, "duration_s": r["duration"], "mean_speed_cm_s": v,
                   "filter_speed_median_cm_s": vf}
            if args.roll_mm:
                line += f"; distance error {d_mm - args.roll_mm:+.1f} mm vs ruler {args.roll_mm:g} mm"
                row["ruler_mm"] = args.roll_mm
            print(line)
            rows.append(row)
    if rows:
        import pandas as pd

        out = REPO_ROOT / "results" / "tables" / f"tabletop_validation_{video.stem.replace('tabletop_', '')}.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print("\nwrote", out.relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()

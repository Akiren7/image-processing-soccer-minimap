"""Live tabletop demo: phone camera (as a webcam) above the printed pitch, or a recorded video.

1. Calibration: M1 in tabletop mode (configs/tabletop.yaml -> m1) on the first frames; the best
   accepted homography is kept (the camera is fixed). Press c to calibrate again.
2. Every frame: red / blue pawns and the orange ball by colour (src/soccer_minimap/live/tabletop.py),
   positions on the minimap, time heatmaps of both teams and the ball, distance per pawn and the
   ball speed. With --pawns N (default configs/tabletop.yaml -> live.pawns_per_colour) there are at
   most N ids per colour: a pawn hidden by a hand keeps its id and last position (outlined on the
   minimap), and one carried elsewhere takes over its id once it has been put down.

Keys: q quit · c recalibrate · r reset heatmaps / distances · s screenshot ·
      v start / stop recording (raw camera + rendered view, results/videos/)
Without a window (Colab, recorded video): --no-window --out results/videos/tabletop_out.mp4

usage:
  python scripts/tabletop_live.py --camera 0
  python scripts/tabletop_live.py --camera 1 --bw --scale 400     (black-and-white A4 home print)
  python scripts/tabletop_live.py --camera 1 --scale 300           (A3 print, 1:300)
  python scripts/tabletop_live.py --camera 1 --ball-color white    (white table-tennis ball)
Colours: tune them with scripts/tabletop_colors.py first; it writes configs/tabletop_colors.yaml,
which overrides configs/tabletop.yaml -> live.colors (delete the file to go back to the defaults).
  python scripts/tabletop_live.py --video my_recording.mp4 --no-window --out results/videos/tabletop_out.mp4
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from soccer_minimap.config import REPO_ROOT, load_config, merge_config  # noqa: E402
from soccer_minimap.io import imwrite  # noqa: E402
from soccer_minimap.live.tabletop import TabletopSession, load_live_config  # noqa: E402
from soccer_minimap.live.tabletop_view import calibrate, draw  # noqa: E402
from soccer_minimap.photo_demo import m1_config  # noqa: E402
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate  # noqa: E402
from soccer_minimap.videoio import H264Writer, retime  # noqa: E402


def times_file(video) -> Path:
    """Frame times written next to a v-recording (the live loop is slower than the camera)."""
    v = Path(video)
    return v.with_name(v.stem + "_times.csv")


def open_source(args):
    if args.video:
        tmp = Path(tempfile.mkdtemp()) / ("in" + Path(args.video).suffix)    # ASCII path for VideoCapture
        shutil.copy(args.video, tmp)
        return cv2.VideoCapture(str(tmp)), True
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap, False


def stop_recording(rec, rec_path, rec_view, times, stamp):
    """Finish a v-recording: the raw camera (re-processable, e.g. notebook 05) and the rendered view
    with minimap and heatmap (H.264, for slides) both go to results/videos/. Frames are written at
    a nominal 30 fps but arrive at the loop's rate (8-17 fps), so both files are re-timed to the
    measured rate and the exact frame times go to tabletop_rec_<stamp>_times.csv, which
    --video reads (ball speed needs the real time steps)."""
    rec.release()
    dst = REPO_ROOT / "results" / "videos" / f"tabletop_rec_{stamp}.mp4"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(rec_path), str(dst))
    view = Path(rec_view.close())
    t = np.asarray(times, float) - (times[0] if times else 0.0)
    fps_real = (len(t) - 1) / t[-1] if len(t) > 1 and t[-1] > 0 else 30.0
    for f in (dst, view):
        retime(f, 30.0, fps_real)
    np.savetxt(times_file(dst), np.column_stack([np.arange(len(t)), t]), fmt=["%d", "%.4f"], delimiter=",",
               header="frame,t_s", comments="")
    print(f"saved {dst.relative_to(REPO_ROOT).as_posix()} ({len(t)} frames, {t[-1] if len(t) else 0:.1f} s, "
          f"{fps_real:.1f} fps) + frame times")
    print("saved", view.relative_to(REPO_ROOT).as_posix())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None, help="recorded video instead of the camera")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--calib-frames", type=int, default=7)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--out", default=None, help="write the rendered view to this mp4")
    ap.add_argument("--bw", action="store_true", help="black-and-white print: grey instead of green pitch mask")
    ap.add_argument("--scale", type=float, default=None, help="print scale 1:N (default configs/tabletop.yaml: 200 = A2; "
                    "400 for the A4 test print)")
    ap.add_argument("--ball-color", choices=["orange", "white"], default=None,
                    help="ball colour (default configs/tabletop.yaml -> live.ball_color: orange)")
    ap.add_argument("--ball-mm", type=float, default=None, help="ball diameter in mm (default 40, table tennis)")
    ap.add_argument("--colors", default=None, help="colour override yaml (default configs/tabletop_colors.yaml if it exists)")
    ap.add_argument("--pawns", type=int, default=None,
                    help="pawns of each colour on the table (default configs/tabletop.yaml: 4; 0 = any number)")
    args = ap.parse_args()

    tab = load_config("tabletop")
    live = load_live_config(tab, args.colors, args.ball_color)
    if args.ball_mm:
        live["ball_diameter_mm"] = args.ball_mm
    if args.pawns is not None:
        live["pawns_per_colour"] = args.pawns
    scale = args.scale or tab["scale"]
    # printed line width of the preset with this scale (white ball: the lines are wiped by an opening)
    live["line_width_mm"] = next((pr["line_width_mm"] for pr in tab["print"]["presets"].values()
                                  if float(pr["scale"]) == float(scale)), 3.0)
    print(f"ball colour: {live['ball_color']}")
    print(f"scale 1:{scale:.0f}, ball {live['ball_diameter_mm']:.0f} mm, "
          f"{live.get('pawns_per_colour') or 'any number of'} pawns per colour, colours from",
          live.get("_colors_from", "configs/tabletop.yaml"))
    cfg_m1, _ = m1_config("tabletop")
    if args.bw:
        cfg_m1 = merge_config(cfg_m1, tab.get("m1_bw"))
    tpl = PitchTemplate()
    renderer = MinimapRenderer(tpl, scale_px_per_m=6, margin_m=4)
    cap, is_file = open_source(args)
    if not cap.isOpened():
        raise SystemExit("cannot open the camera / video")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_times = None
    if args.video and times_file(args.video).exists():          # a v-recording: use the real frame times
        frame_times = np.loadtxt(times_file(args.video), delimiter=",", skiprows=1, ndmin=2)[:, 1]
        print(f"frame times from {times_file(args.video).name}")
        if len(frame_times) > 1 and frame_times[-1] > 0:
            fps_in = (len(frame_times) - 1) / frame_times[-1]       # --out plays at the real speed

    def grab_calibration():
        frames = []
        while len(frames) < args.calib_frames:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        res = calibrate(frames, cfg_m1, tpl)
        print("calibration:", "ok, score %.0f, %s" % (res["score"], res["support"]) if res else "FAILED (move the camera so the whole pitch is "
              "in view, 45-60 degrees, ruler side), press c to retry")
        return res

    def new_session(H):
        s = TabletopSession(H, (args.width, args.height), live, scale)
        if s.ball_kernel:
            k = s.ball_kernel
            print(f"white ball: line-removal kernel {k['ksize']} px (line {k['line_px']:.1f} px near, "
                  f"ball {k['ball_px']:.0f} px far)" + ("" if k["ok"] else
                  "  WARNING: ball too small next to the lines - raise the camera or bring it closer"))
        return s

    res = grab_calibration()
    sess = new_session(res["H"]) if res else None
    writer, rec_path, rec_view, trail, cache = None, None, None, [], {}
    out_path = Path(args.out) if args.out else None
    t0, n, last = time.time(), 0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != args.width:
                frame = cv2.resize(frame, (args.width, args.height))
            if not is_file:
                t = time.time() - t0
            elif frame_times is not None and n < len(frame_times):
                t = float(frame_times[n])
            else:
                t = n / fps_in
            n += 1
            if sess is None:
                view = frame.copy()
                cv2.putText(view, "not calibrated - press c", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                st = sess.step(frame, t)
                if st.ball is not None:
                    trail = (trail + [st.ball])[-30:]
                now = time.time()
                fps_txt = f"{1.0 / max(now - last, 1e-6):.0f} fps"
                last = now
                view = draw(frame, sess.H, st, sess, renderer, tpl, fps_txt, trail, cache)
            if out_path is not None:
                if writer is None:
                    view_even = view.shape[1] - view.shape[1] % 2, view.shape[0] - view.shape[0] % 2
                    writer = H264Writer(out_path, fps_in, view_even)       # H.264: plays on phones / in slides
                writer.write(view[: writer.size[1], : writer.size[0]])
            if args.no_window:
                continue
            cv2.imshow("tabletop", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                res = grab_calibration()
                sess = new_session(res["H"]) if res else None
            if key == ord("r") and sess is not None:
                sess = new_session(sess.H)
                trail, cache = [], {}
            if key == ord("s"):
                p = REPO_ROOT / "results" / "debug" / "tabletop" / f"screenshot_{int(time.time())}.png"
                imwrite(p, view)
                print("saved", p.relative_to(REPO_ROOT).as_posix())
            if key == ord("v"):
                if rec_path is None:
                    rec_path, rec_times = Path(tempfile.mkdtemp()) / "rec.mp4", []
                    rec = cv2.VideoWriter(str(rec_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, frame.shape[1::-1])
                    stamp = int(time.time())
                    view_even = view.shape[1] - view.shape[1] % 2, view.shape[0] - view.shape[0] % 2
                    rec_view = H264Writer(REPO_ROOT / "results" / "videos" / f"tabletop_view_{stamp}.mp4", 30.0, view_even)
                    print("recording the raw camera + the rendered view ... press v to stop")
                else:
                    stop_recording(rec, rec_path, rec_view, rec_times, stamp)
                    rec_path = None
            if rec_path is not None:
                rec.write(frame)
                rec_times.append(time.time())
                rec_view.write(view[: rec_view.size[1], : rec_view.size[0]])
    except KeyboardInterrupt:                  # Ctrl+C in the terminal: stop cleanly
        print("stopped (Ctrl+C)")
    finally:
        if rec_path is not None:               # a recording still running is kept
            stop_recording(rec, rec_path, rec_view, rec_times, stamp)
        cap.release()
        if writer is not None:
            print("wrote", writer.close())
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

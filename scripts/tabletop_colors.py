"""HSV colour tuning for the tabletop demo (red / blue pawns, orange ball) in the room's lighting.

Shows the camera (or a recorded video / an image) and the red, blue and ball masks side by side.
Trackbars (window "controls") set the HSV box and the minimum blob area of the selected colour;
a hue low above the hue high wraps around 0 (red: e.g. 170 .. 6).

Mouse / keys (in the "tabletop colors" window):
  click         print the HSV of the pixel (5x5 median) and add it as a sample of the selected colour
  1 / 2 / 3     select red / blue / ball
  a             fit the selected colour's box to its clicked samples (hue +- 8, S/V lower bounds)
  x             clear the samples of the selected colour
  space         pause / play (video, camera)
  s             save -> configs/tabletop_colors.yaml (tabletop_live.py loads it automatically and
                overrides configs/tabletop.yaml -> live.colors; delete the file to go back)
  q / Esc       quit (without saving)

Quick recipe in class (a few minutes): put a red pawn, a blue pawn and the ball on the pitch;
press 1 and click the red pawn on its lit and shaded side, press a; same with 2 (blue) and 3 (ball);
check that the masks show the objects as solid blobs and nothing else on the pitch (raise S low
if the hand / skin shows up as red or ball), press s.

usage:
  python scripts/tabletop_colors.py --camera 1
  python scripts/tabletop_colors.py --camera 1 --ball-color white     (tune the white ball; saved separately)
  python scripts/tabletop_colors.py --video results/videos/tabletop_rec_1795881164.mp4
  python scripts/tabletop_colors.py --image photo.jpg
  python scripts/tabletop_colors.py --video rec.mp4 --frame 120 --snapshot results/debug/tabletop/colors.png  (no window)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from soccer_minimap.config import REPO_ROOT, load_config  # noqa: E402
from soccer_minimap.io import imread, imwrite  # noqa: E402
from soccer_minimap.live.tabletop import (bounds_from_ranges, colour_mask, find_blobs, fit_hsv_bounds,  # noqa: E402
                                          fit_white_bounds,
                                          load_live_config, ranges_from_bounds)
from tabletop_live import open_source  # noqa: E402  (same camera capture as the live demo)

COLOURS = ["red", "blue", "ball"]
TINT = {"red": (40, 40, 230), "blue": (230, 120, 30), "ball": (0, 160, 255)}
BARS = [("H low", 179), ("H high", 179), ("S low", 255), ("S high", 255), ("V low", 255), ("V high", 255),
        ("min area", 2000)]
PANEL = (640, 360)


class State:
    def __init__(self, live: dict):
        self.bounds = {c: list(bounds_from_ranges(live["colors"][c]["ranges"])) for c in COLOURS}
        self.min_area = {c: int(live["colors"][c].get("min_area", 40)) for c in COLOURS}
        self.samples = {c: [] for c in COLOURS}
        self.sel = "red"
        self.msg = "click a pixel to read its HSV"
        self.hsv = None

    def colors(self) -> dict:
        return {c: {"ranges": ranges_from_bounds(*self.bounds[c]), "min_area": self.min_area[c], "max_area": 10 ** 9}
                for c in COLOURS}


def render(frame: np.ndarray, st: State) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    st.hsv = hsv
    colors = st.colors()
    blobs = find_blobs(frame, colors)
    vis = frame.copy()
    panels = []
    for c in COLOURS:
        m = colour_mask(hsv, colors[c]["ranges"]) > 0
        vis[m] = (0.45 * vis[m] + 0.55 * np.array(TINT[c])).astype(np.uint8)
        p = np.zeros_like(frame)
        p[m] = TINT[c]
        for b in blobs[c]:
            x0, y0, x1, y1 = b.bbox.astype(int)
            cv2.rectangle(p, (x0, y0), (x1, y1), (255, 255, 255), 2)
        pane = cv2.resize(p, PANEL, interpolation=cv2.INTER_NEAREST)
        txt = f"{c}: {len(blobs[c])} blobs >= {st.min_area[c]} px   H {st.bounds[c][0]}-{st.bounds[c][1]} " \
              f"S {st.bounds[c][2]}-{st.bounds[c][3]} V {st.bounds[c][4]}-{st.bounds[c][5]}"
        cv2.putText(pane, ("> " if c == st.sel else "") + txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(pane)
    top = cv2.resize(vis, PANEL)
    cv2.putText(top, st.msg, (8, PANEL[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(top, st.msg, (8, PANEL[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([np.hstack([top, panels[0]]), np.hstack([panels[1], panels[2]])])


def save(st: State, path: Path, ball_color: str = "orange") -> None:
    """Writes red / blue and the ball as ball_<colour>; entries of the other ball colour already
    in the file are kept (orange and white can both be tuned)."""
    old = {}
    if path.exists():
        old = dict((yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("colors", {}))
        if "ball" in old:                                   # old files: plain "ball" = orange
            old.setdefault("ball_orange", old.pop("ball"))
    new = {("ball_" + ball_color if c == "ball" else c): {"ranges": ranges_from_bounds(*st.bounds[c]),
                                                          "min_area": st.min_area[c]} for c in COLOURS}
    data = {"colors": {**old, **new}}
    head = ("# Written by scripts/tabletop_colors.py: overrides configs/tabletop.yaml -> live.colors\n"
            "# (HSV in OpenCV units, H 0-179; min_area in px at 1280 x 720). Delete to use the defaults.\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(head + yaml.safe_dump(data, default_flow_style=None, sort_keys=False), encoding="utf-8")
    print("saved", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--image", default=None)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--frame", type=int, default=0, help="start frame of a video")
    ap.add_argument("--out", default=None, help="colour file to write (default: live.colors_file, "
                    "configs/tabletop_colors.yaml)")
    ap.add_argument("--ball-color", choices=["orange", "white"], default=None,
                    help="which ball to tune (default configs/tabletop.yaml -> live.ball_color)")
    ap.add_argument("--snapshot", default=None, help="render one frame to this png and exit (no window)")
    args = ap.parse_args()

    tab = load_config("tabletop")
    live = load_live_config(tab, ball_color=args.ball_color)
    ball_color = live["ball_color"]
    print("ball colour:", ball_color, "(white: the printed lines also light up here; the live mode wipes them "
          "with an opening sized from the calibration)" if ball_color == "white" else "")
    out = Path(args.out) if args.out else REPO_ROOT / tab["live"].get("colors_file", "configs/tabletop_colors.yaml")
    st = State(live)
    print("colours from", live.get("_colors_from", "configs/tabletop.yaml"))

    cap, is_file = (None, True) if args.image else open_source(args)
    if cap is not None and not cap.isOpened():
        raise SystemExit("cannot open the camera / video")
    if cap is not None and args.frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)

    def read():
        if args.image:
            return imread(args.image)
        ok, f = cap.read()
        if not ok and is_file:                       # loop the video
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = cap.read()
        return f if ok else None

    frame = read()
    if frame is None:
        raise SystemExit("no frame")
    if frame.shape[1] != args.width:
        frame = cv2.resize(frame, (args.width, args.height))
    if args.snapshot:
        imwrite(args.snapshot, render(frame, st))
        print("wrote", args.snapshot)
        return

    cv2.namedWindow("tabletop colors", cv2.WINDOW_NORMAL)
    cv2.namedWindow("controls", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("controls", 520, 330)
    syncing = {"on": True}                           # no callback updates while the bars are created

    def on_bar(_=None):
        if syncing["on"]:
            return
        vals = [cv2.getTrackbarPos(n, "controls") for n, _ in BARS]
        st.bounds[st.sel] = vals[:6]
        st.min_area[st.sel] = vals[6]

    for name, mx in BARS:
        cv2.createTrackbar(name, "controls", 0, mx, on_bar)

    def sync_bars():
        syncing["on"] = True
        for (name, _), v in zip(BARS, st.bounds[st.sel] + [st.min_area[st.sel]]):
            cv2.setTrackbarPos(name, "controls", int(v))
        syncing["on"] = False

    sync_bars()

    def on_mouse(ev, x, y, flags, _):
        if ev != cv2.EVENT_LBUTTONDOWN or st.hsv is None or x >= PANEL[0] or y >= PANEL[1]:
            return                                   # only the top-left (camera) panel is clickable
        h, w = st.hsv.shape[:2]
        px, py = int(x * w / PANEL[0]), int(y * h / PANEL[1])
        patch = st.hsv[max(py - 2, 0):py + 3, max(px - 2, 0):px + 3].reshape(-1, 3)
        hsv = np.median(patch, axis=0).astype(int)
        st.samples[st.sel].append(hsv)
        st.msg = f"({px},{py}) HSV {tuple(hsv)} -> {st.sel} sample {len(st.samples[st.sel])} (a: fit)"
        print(st.msg)

    cv2.setMouseCallback("tabletop colors", on_mouse)
    paused = bool(args.image)
    while True:
        if not paused:
            f = read()
            if f is not None:
                frame = f if f.shape[1] == args.width else cv2.resize(f, (args.width, args.height))
        cv2.imshow("tabletop colors", render(frame, st))
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in (ord("1"), ord("2"), ord("3")):
            st.sel = COLOURS[key - ord("1")]
            sync_bars()
            st.msg = f"selected {st.sel}: click it on the lit and the shaded side, then a"
        if key == ord("a"):
            if st.samples[st.sel]:
                fit = fit_white_bounds if (st.sel == "ball" and ball_color == "white") else fit_hsv_bounds
                st.bounds[st.sel] = list(fit(st.samples[st.sel]))
                sync_bars()
                st.msg = f"{st.sel}: box fitted to {len(st.samples[st.sel])} samples"
            else:
                st.msg = f"{st.sel}: click some pixels first"
        if key == ord("x"):
            st.samples[st.sel] = []
            st.msg = f"{st.sel}: samples cleared"
        if key == ord(" "):
            paused = not paused or bool(args.image)
        if key == ord("s"):
            save(st, out, ball_color)
            st.msg = f"saved {out.name}"
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

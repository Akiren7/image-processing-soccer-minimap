"""Photo demo: M1 calibration (and optionally player detection) on any image -> minimap.

Works on broadcast frames or screenshots and on phone photos of the printed tabletop pitch:

  python scripts/demo_photo.py my_frame.jpg --players          # broadcast image, players on the minimap
  python scripts/demo_photo.py photos/ --tabletop              # every image in a folder, printed pitch
  python scripts/demo_photo.py --gsr SNGS-045 --frames 1 376   # SoccerNet-GSR frames (fetched on demand);
                                                               # also reports the error against the labels
  python scripts/demo_photo.py --list-gsr valid                # clip names of a split

For every image a figure is written to results/debug/photo_demo/<name>_m1.jpg:
  (1) pitch-mask outline and Hough segments, (2) the pitch model drawn with M1's homography
  (red: accepted, blue: rejected best guess), (3) minimap with the area the camera sees and
  the projected players, (4) a text summary.

Without the command line: app/photo_demo_app.py (browser app, Windows: run_photo_demo.bat).

Tabletop photos: hold the phone on the long side of the print that has the ruler, 45-60 degrees
from the table, with the whole pitch in the frame. iPhone HEIC photos must be converted to JPG.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from soccer_minimap import photo_demo as pd
from soccer_minimap.config import REPO_ROOT, load_config
from soccer_minimap.io import imread, imwrite
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate

OUT_DIR = REPO_ROOT / "results" / "debug" / "photo_demo"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def iter_images(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXT)
        else:
            yield p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="image files or folders")
    ap.add_argument("--tabletop", action="store_true", help="photo of the printed pitch (configs/tabletop.yaml)")
    ap.add_argument("--players", action="store_true", help="detect people and the ball with YOLO")
    ap.add_argument("--no-prior", action="store_true", help="experiment: switch the camera prior off")
    ap.add_argument("--gsr", metavar="CLIP", help="SoccerNet-GSR clip, e.g. SNGS-045 (frames fetched on demand)")
    ap.add_argument("--split", default="valid", help="split of --gsr (tune on valid, report on test)")
    ap.add_argument("--frames", type=int, nargs="+", default=[1, 251, 501], help="frame numbers for --gsr (1-750)")
    ap.add_argument("--list-gsr", metavar="SPLIT", help="print the clip names of a SoccerNet-GSR split and exit")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--show", action="store_true", help="also show every figure in a window (any key: next)")
    args = ap.parse_args()

    if args.list_gsr:
        from soccer_minimap.datasets.soccernet_gsr import list_sequences
        print(" ".join(list_sequences(args.list_gsr)))
        return
    if not args.images and not args.gsr:
        ap.error("give image files/folders or --gsr CLIP")

    cfg, mode = pd.m1_config("tabletop" if args.tabletop else "broadcast", camera_prior=not args.no_prior)
    tpl = PitchTemplate()
    renderer = MinimapRenderer.from_config(tpl, load_config("pitch"))
    detector = None
    if args.players:
        from soccer_minimap.detection.yolo_detector import YoloDetector
        dcfg = load_config("detection")
        detector = YoloDetector.from_config(dcfg)

    jobs = [(p.name, p.stem, lambda p=p: imread(p), None) for p in iter_images(args.images)]
    if args.gsr:
        from soccer_minimap.datasets.soccernet_gsr import GSRSequence, download_sequence
        seq = GSRSequence(download_sequence(args.gsr, args.split, frames=args.frames))
        for i, f in enumerate(seq.frames):
            if f.frame in args.frames:
                jobs.append((f"{args.gsr} frame {f.frame}", f"{args.gsr}_{f.frame:06d}",
                             lambda i=i: seq.image(i), f))

    args.out.mkdir(parents=True, exist_ok=True)
    for name, stem, load, frame in jobs:
        img = load()
        if img is None:
            print(f"{name}: cannot read the image (HEIC? convert it to JPG)")
            continue
        out = pd.analyze(img, cfg, tpl, detector, dcfg if detector else None, frame)
        res, gsr, timing = out["res"], out["gsr"], out["timing"]
        fig = pd.make_figure(name, img, out, mode, renderer, tpl)
        path = args.out / f"{stem}_m1.jpg"
        imwrite(path, fig)
        extra = f", grid error {gsr['grid_err']:.2f} m" if gsr else ""
        print(f"{name}: {res['status']} ({res.get('kind') or '-'}, score {res['score']:.0f}{extra}, "
              f"{timing['M1']:.2f} s) -> {rel(path)}")
        if args.show:
            cv2.imshow("M1 photo demo (any key: next)", pd.to_width(fig, 1600))
            cv2.waitKey(0)
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""Verify the SN-GSR pitch coordinate convention and line-name mapping.

For every frame a homography is fitted (RANSAC) from the players' image foot points
to their annotated pitch positions. The hand-annotated pitch lines are then mapped to
the pitch with that H and compared with the template element they are mapped to in
GSR_LINE_TO_TEMPLATE. If the convention (origin, axis directions) and the name
mapping are right, the annotated lines land on the template lines (error ~ 0.x m).
The same is done for the three mirrored alternatives, which must be clearly worse.

Outputs a table and results/debug/gsr_convention_<seq>.png (frame + minimap).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from soccer_minimap.config import REPO_ROOT
from soccer_minimap.datasets.soccernet_gsr import DEFAULT_ROOT, GSR_LINE_TO_TEMPLATE, GSRSequence
from soccer_minimap.geometry import apply_homography
from soccer_minimap.io import imwrite
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate, overlay_template_on_image

L, W = 105.0, 68.0
HYPOTHESES = {  # applied on top of gsr_to_pitch (which assumes "as is")
    "as is (x+52.5, y+34)": lambda p: p,
    "flip y": lambda p: np.c_[p[:, 0], W - p[:, 1]],
    "flip x": lambda p: np.c_[L - p[:, 0], p[:, 1]],
    "flip x and y": lambda p: np.c_[L - p[:, 0], W - p[:, 1]],
}
PEOPLE = {"player", "goalkeeper", "referee"}


def fit_h(frame, transform):
    objs = [o for o in frame.objects if o.role in PEOPLE and o.pitch_xy is not None
            and -5 <= o.pitch_xy[0] <= L + 5 and -5 <= o.pitch_xy[1] <= W + 5]
    if len(objs) < 6:
        return None, 0
    src = np.array([o.foot_px for o in objs])
    dst = transform(np.array([o.pitch_xy for o in objs]))
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 0.5)
    return H, int(inl.sum()) if inl is not None else 0


def line_error(frame, H, template):
    """Mean distance (m) between annotated line points mapped by H and their template element."""
    elems = {e.name: e for e in template.elements}
    ref = (frame.width / 2, frame.height - 1)
    d = []
    for name, pts in frame.lines.items():
        if name not in GSR_LINE_TO_TEMPLATE:
            continue
        p = apply_homography(H, pts, ref=ref)
        e = elems[GSR_LINE_TO_TEMPLATE[name]]
        d += [e.distance(q) for q in p if np.all(np.isfinite(q))]
    return float(np.mean(d)) if d else np.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--seqs", nargs="+", default=["SNGS-022", "SNGS-040", "SNGS-087"])
    args = ap.parse_args()
    tpl = PitchTemplate()

    print(f"{'sequence':10} | " + " | ".join(f"{h:>20}" for h in HYPOTHESES) + " | frames")
    for s in args.seqs:
        seq = GSRSequence(DEFAULT_ROOT / args.split / s)
        errs = {h: [] for h in HYPOTHESES}
        for fr in seq.frames:
            for h, tf in HYPOTHESES.items():
                H, _ = fit_h(fr, tf)
                if H is not None:
                    errs[h].append(line_error(fr, H, tpl))
        print(f"{s:10} | " + " | ".join(f"{np.nanmean(v):>18.2f} m" for v in errs.values()) + f" | {len(seq)}")

        # visual check on the middle frame with the accepted convention
        i = len(seq) // 2
        fr, img = seq[i], seq.image(i)
        H, n_inl = fit_h(fr, HYPOTHESES["as is (x+52.5, y+34)"])
        view = overlay_template_on_image(img, H, tpl, color=(0, 0, 255), thickness=2)
        for name, pts in fr.lines.items():
            cv2.polylines(view, [np.round(pts).astype(np.int32)], False, (0, 255, 255), 1, cv2.LINE_AA)
        for o in fr.objects:
            if o.role in PEOPLE:
                cv2.circle(view, tuple(np.round(o.foot_px).astype(int)), 5, (255, 255, 0), -1)
        r = MinimapRenderer(tpl, scale_px_per_m=img.shape[0] / 76, margin_m=4)
        team_col = {"left": (40, 40, 220), "right": (220, 120, 30), None: (0, 230, 230)}
        objs = [o for o in fr.objects if o.role in PEOPLE and o.pitch_xy is not None]
        mm = r.draw_points(r.draw_pitch(), np.array([o.pitch_xy for o in objs]),
                           colors=[team_col[o.team] for o in objs], radius=10)
        mm = cv2.resize(mm, (int(mm.shape[1] * img.shape[0] / mm.shape[0]), img.shape[0]))
        out = np.hstack([view, mm])
        cv2.putText(out, f"{s} frame {fr.frame}: red = template via H fitted on players ({n_inl} inliers), "
                         f"yellow = annotated lines", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        imwrite(REPO_ROOT / "results" / "debug" / f"gsr_convention_{s}.png", cv2.resize(out, None, fx=0.5, fy=0.5))


if __name__ == "__main__":
    main()

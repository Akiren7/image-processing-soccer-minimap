"""Render the pitch template with numbered keypoints to results/debug/pitch_template.png
and print the keypoint table (id, name, kind, x, y)."""
from __future__ import annotations

import argparse
from pathlib import Path

from soccer_minimap.config import REPO_ROOT, load_config
from soccer_minimap.io import imwrite
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="pitch")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "debug" / "pitch_template.png"))
    args = ap.parse_args()

    cfg = load_config(args.config)
    tpl = PitchTemplate.from_config(cfg)
    renderer = MinimapRenderer.from_config(tpl, cfg)
    img = renderer.draw_keypoints(renderer.draw_pitch(), show_ids=True)

    out = Path(args.out)
    imwrite(out, img)

    print(f"{'id':>3}  {'name':<18} {'kind':<13} {'x':>7} {'y':>7}")
    for k in tpl.keypoints:
        print(f"{k.id:>3}  {k.name:<18} {k.kind:<13} {k.xy[0]:7.3f} {k.xy[1]:7.3f}")
    print(f"\nsaved {out}  ({img.shape[1]}x{img.shape[0]} px)")


if __name__ == "__main__":
    main()

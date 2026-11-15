"""Write the printable tabletop pitch as exact-size PDFs (plus PNG previews).

    python scripts/make_printable_pitch.py            # all presets (A2 demo, A4 test)
    python scripts/make_printable_pitch.py --preset A4

Print at 100 % / "actual size" (never "fit to page") and check the 100 mm ruler.
"""
from __future__ import annotations

import argparse

from soccer_minimap.config import REPO_ROOT, load_config
from soccer_minimap.live.printable import pitch_layout, save_pitch_pdf
from soccer_minimap.pitch import PitchTemplate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", nargs="*", help="preset names from configs/tabletop.yaml (default: all)")
    ap.add_argument("--out", default=str(REPO_ROOT / "results" / "print"))
    args = ap.parse_args()

    cfg = load_config("tabletop")["print"]
    tpl = PitchTemplate.from_config(load_config("pitch"))
    out = __import__("pathlib").Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.preset or cfg["presets"]:
        preset = cfg["presets"][name]
        stem = f"pitch_{name}_1to{preset['scale']}"
        save_pitch_pdf(out / f"{stem}.pdf", preset, tpl, cfg["colors"], label=name,
                       preview_png=out / f"{stem}_preview.png")
        lay = pitch_layout(preset, tpl)
        print(f"{name}: paper {lay['paper'][0]} x {lay['paper'][1]} mm, pitch "
              f"{lay['pitch_mm'][0]:.1f} x {lay['pitch_mm'][1]:.1f} mm, lines {preset['line_width_mm']} mm "
              f"-> {(out / stem).relative_to(REPO_ROOT).as_posix()}.pdf")


if __name__ == "__main__":
    main()

"""Printable pitch for the tabletop demo: a vector PDF at exact physical size.

The drawing is generated from the same PitchTemplate that the calibration uses, so
the printed pitch and the model are guaranteed to match. Lines are drawn thicker than
their scaled real width (otherwise a camera could not see them); positions refer to
line centres, so the thickness does not change the geometry.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from ..pitch.template import LineSegment, PitchTemplate  # noqa: E402

MM_PER_INCH = 25.4
PT_PER_MM = 72.0 / MM_PER_INCH


def pitch_layout(preset: dict, template: PitchTemplate) -> dict:
    """Pitch placement on the paper, in millimetres (origin top-left of the paper)."""
    pw, ph = preset["paper_mm"]
    m2mm = 1000.0 / preset["scale"]
    L, W = template.dims.length * m2mm, template.dims.width * m2mm
    return {"paper": (pw, ph), "m2mm": m2mm, "pitch_mm": (L, W),
            "origin": ((pw - L) / 2, (ph - W) / 2), "margin": preset["margin_mm"]}


def make_pitch_figure(preset: dict, template: PitchTemplate, colors: dict, label: str = ""):
    lay = pitch_layout(preset, template)
    pw, ph = lay["paper"]
    m2mm, (ox, oy), margin = lay["m2mm"], lay["origin"], lay["margin"]
    lw_mm = preset["line_width_mm"]
    L, W = lay["pitch_mm"]
    if L + 2 * lw_mm > pw - 2 * margin or W + 2 * lw_mm > ph - 2 * margin:
        raise ValueError("pitch does not fit on the paper at this scale")

    fig = plt.figure(figsize=(pw / MM_PER_INCH, ph / MM_PER_INCH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, pw)
    ax.set_ylim(ph, 0)                       # y down, like the pitch convention
    ax.axis("off")
    ax.add_patch(Rectangle((margin, margin), pw - 2 * margin, ph - 2 * margin, color=colors["grass"], lw=0))

    lw_pt = lw_mm * PT_PER_MM
    elems = {e.name: e for e in template.elements}
    for name, poly in template.polylines(step=0.05):
        p = poly * m2mm + (ox, oy)
        # straight lines: projecting caps fill the corners exactly (every end point lies on
        # another line of the same width); arcs: butt caps so they do not overshoot
        cap = "projecting" if isinstance(elems[name], LineSegment) else "butt"
        ax.plot(p[:, 0], p[:, 1], color=colors["line"], linewidth=lw_pt,
                solid_capstyle=cap, solid_joinstyle="round")
    for k in template.keypoints:
        if k.kind == "spot":
            c = (k.xy[0] * m2mm + ox, k.xy[1] * m2mm + oy)
            ax.add_patch(Circle(c, radius=0.8 * lw_mm, color=colors["line"], lw=0))

    # 100 mm control ruler in the grass below the left half of the pitch
    y0 = oy + W + lw_mm + 3
    ax.add_patch(Rectangle((ox, y0), 100, 1.2, color=colors["text"], lw=0))
    for t in range(0, 101, 10):
        ax.add_patch(Rectangle((ox + t - 0.15, y0 - 1.0), 0.3, 1.0 if t % 50 else 2.2, color=colors["text"], lw=0))
    scale = preset["scale"]
    ax.text(ox + 104, y0 + 0.6, f"100 mm  |  scale 1:{scale}  (1 mm = {scale / 1000:g} m)  {label}",
            color=colors["text"], fontsize=6 if pw < 400 else 9, va="center")
    return fig


def save_pitch_pdf(path, preset: dict, template: PitchTemplate, colors: dict, label: str = "",
                   preview_png=None, preview_dpi: int = 150) -> None:
    fig = make_pitch_figure(preset, template, colors, label)
    fig.savefig(path)                        # page size = figure size = exact paper size
    if preview_png is not None:
        fig.savefig(preview_png, dpi=preview_dpi)
    plt.close(fig)

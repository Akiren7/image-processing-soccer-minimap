"""Heatmaps on the pitch.

A broadcast camera sees only part of the pitch at a time (about a quarter on SoccerNet-GSR),
and it follows the ball. A plain count of player positions therefore mostly shows where the
camera looked. The team heatmap is normalised by coverage: for every 1 m cell,

    density = (player observations in the cell) / (frames in which the cell was in view),

so a cell's value is "average number of players there while we could see it". Cells never in
view have no value (drawn grey: no data). Player and ball heatmaps count time (frames / fps).
"""
from __future__ import annotations

import cv2
import numpy as np

from ..geometry import apply_homography

L, WD = 105.0, 68.0


class PitchGrid:
    def __init__(self, cell_m: float = 1.0, margin_m: float = 0.0):
        self.cell = cell_m
        self.margin = margin_m
        self.nx = int(np.ceil((L + 2 * margin_m) / cell_m))
        self.ny = int(np.ceil((WD + 2 * margin_m) / cell_m))
        xs = (np.arange(self.nx) + 0.5) * cell_m - margin_m
        ys = (np.arange(self.ny) + 0.5) * cell_m - margin_m
        gx, gy = np.meshgrid(xs, ys)
        self.centres = np.column_stack([gx.ravel(), gy.ravel()])

    def index(self, pts) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(pts, float).reshape(-1, 2)
        ok = np.isfinite(pts).all(1)
        ix = np.floor((pts[:, 0] + self.margin) / self.cell).astype(int, copy=False) if len(pts) else np.zeros(0, int)
        iy = np.floor((pts[:, 1] + self.margin) / self.cell).astype(int, copy=False) if len(pts) else np.zeros(0, int)
        ok &= (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return ix[ok], iy[ok]

    def visible(self, H: np.ndarray, img_size: tuple[int, int]) -> np.ndarray:
        """(ny, nx) mask of the cells whose centre is inside the image and in front of the camera."""
        W, Hh = img_size
        ref_pitch = apply_homography(H, np.array([[W / 2, Hh - 1.0]]))[0]
        px, ok = apply_homography(np.linalg.inv(H), self.centres, return_valid=True, ref=ref_pitch)
        ok &= (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < Hh)
        return ok.reshape(self.ny, self.nx)


class HeatmapAccumulator:
    """Counts of positions per cell, with optional coverage (frames in view per cell)."""

    def __init__(self, grid: PitchGrid | None = None):
        self.grid = grid or PitchGrid()
        self.counts = np.zeros((self.grid.ny, self.grid.nx))
        self.coverage = np.zeros((self.grid.ny, self.grid.nx))
        self.frames = 0

    def add(self, pts, weight: float = 1.0, visible: np.ndarray | None = None) -> None:
        ix, iy = self.grid.index(pts)
        np.add.at(self.counts, (iy, ix), weight)
        if visible is not None:
            self.coverage += visible * weight
        self.frames += 1

    def density(self, smooth_sigma_cells: float = 1.5, min_coverage: float = 5.0) -> np.ndarray:
        """Coverage-normalised density (NaN where the cell was in view in fewer than `min_coverage`
        frames: a few frames are no basis for a density, and they hide brief calibration errors)."""
        c, v = self.counts, self.coverage
        if smooth_sigma_cells > 0:
            c = cv2.GaussianBlur(c, (0, 0), smooth_sigma_cells)
            v = cv2.GaussianBlur(v, (0, 0), smooth_sigma_cells)
        out = np.full_like(c, np.nan)
        ok = v >= min_coverage
        out[ok] = c[ok] / v[ok]
        return out

    def time_map(self, fps: float, smooth_sigma_cells: float = 1.5) -> np.ndarray:
        """Seconds spent per cell (counts are frames)."""
        c = cv2.GaussianBlur(self.counts, (0, 0), smooth_sigma_cells) if smooth_sigma_cells > 0 else self.counts
        return c / fps


def render_heatmap(values: np.ndarray, renderer, cmap: str = "Blues", alpha: float = 1.0,
                   vmax: float | None = None, no_data_bgr=(170, 170, 170)) -> np.ndarray:
    """Draw a (ny, nx) grid of values (NaN = no data) under the pitch lines of a MinimapRenderer.
    Single-hue sequential colour map, lightest colour = 0, grey = no data."""
    import matplotlib

    base = renderer.draw_pitch()
    mh, mw = base.shape[:2]
    v = values.copy()
    vmax = vmax if vmax is not None else (np.nanpercentile(v, 99) if np.isfinite(v).any() else 1.0)
    vmax = max(vmax, 1e-9)
    rgba = matplotlib.colormaps[cmap](np.clip(np.nan_to_num(v, nan=0.0) / vmax, 0, 1))
    img = (rgba[..., :3][..., ::-1] * 255).astype(np.uint8)
    img[np.isnan(v)] = no_data_bgr
    # the grid covers exactly the pitch [0, L] x [0, WD]; place it inside the renderer margin
    x0, y0 = np.round(renderer.to_px(np.array([[0.0, 0.0]]))[0]).astype(int)
    x1, y1 = np.round(renderer.to_px(np.array([[L, WD]]))[0]).astype(int)
    big = cv2.resize(img, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    out = base.copy()
    out[y0:y1, x0:x1] = big
    lines = cv2.inRange(base, np.array(renderer.line, np.uint8), np.array(renderer.line, np.uint8)) > 0
    out[lines] = base[lines]
    return cv2.addWeighted(out, alpha, base, 1 - alpha, 0) if alpha < 1 else out

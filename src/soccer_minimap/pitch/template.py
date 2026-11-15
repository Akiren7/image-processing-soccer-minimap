"""Metric soccer pitch model (105 x 68 m): line elements and keypoints.

Coordinate convention used throughout the project:
    origin = top-left pitch corner, x along the length in [0, L],
    y along the width in [0, W], y pointing *down* (same as image rows).
"Left" means the goal line at x = 0, "top" (T) means the touchline at y = 0.

Keypoint kinds
    intersection : two painted elements cross / meet (detectable by M1).
    on_line      : lies on one painted line but has no local feature
                   (kept for compatibility with the Roboflow 32-point layout).
    tangent      : extreme point of a circle / arc (weakly localised).
    spot         : painted spot (penalty spot, centre spot).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PitchDimensions:
    """Pitch dimensions in metres (IFAB Laws of the Game)."""

    length: float = 105.0
    width: float = 68.0
    penalty_area_depth: float = 16.5
    penalty_area_width: float = 40.32
    goal_area_depth: float = 5.5
    goal_area_width: float = 18.32
    centre_circle_radius: float = 9.15
    penalty_spot_distance: float = 11.0
    penalty_arc_radius: float = 9.15


@dataclass(frozen=True)
class LineSegment:
    name: str
    p1: tuple[float, float]
    p2: tuple[float, float]

    def sample(self, step: float) -> np.ndarray:
        p1, p2 = np.asarray(self.p1, float), np.asarray(self.p2, float)
        n = max(2, int(math.ceil(np.linalg.norm(p2 - p1) / step)) + 1)
        t = np.linspace(0.0, 1.0, n)[:, None]
        return p1 + t * (p2 - p1)

    def distance(self, p: np.ndarray) -> float:
        p1, p2 = np.asarray(self.p1, float), np.asarray(self.p2, float)
        d = p2 - p1
        t = np.clip(np.dot(p - p1, d) / np.dot(d, d), 0.0, 1.0)
        return float(np.linalg.norm(p - (p1 + t * d)))


@dataclass(frozen=True)
class CircleArc:
    """Arc c + r * (cos t, sin t), t from theta_start to theta_end (degrees,
    measured in pitch coordinates, i.e. positive angles turn towards +y)."""

    name: str
    center: tuple[float, float]
    radius: float
    theta_start: float
    theta_end: float

    def sample(self, step: float) -> np.ndarray:
        span = math.radians(self.theta_end - self.theta_start)
        n = max(2, int(math.ceil(abs(span) * self.radius / step)) + 1)
        t = np.linspace(math.radians(self.theta_start), math.radians(self.theta_end), n)
        c = np.asarray(self.center, float)
        return c + self.radius * np.stack([np.cos(t), np.sin(t)], axis=1)

    def distance(self, p: np.ndarray) -> float:
        c = np.asarray(self.center, float)
        v = p - c
        ang = math.degrees(math.atan2(v[1], v[0]))
        # bring the angle into [theta_start, theta_start + 360)
        rel = (ang - self.theta_start) % 360.0
        if rel <= (self.theta_end - self.theta_start) + 1e-9:
            return abs(float(np.linalg.norm(v)) - self.radius)
        ends = self.sample(step=self.radius * 10)[[0, -1]]  # the two arc end points
        return float(np.min(np.linalg.norm(ends - p, axis=1)))


@dataclass(frozen=True)
class Keypoint:
    id: int
    name: str
    xy: tuple[float, float]
    kind: str


@dataclass
class PitchTemplate:
    dims: PitchDimensions = field(default_factory=PitchDimensions)

    def __post_init__(self) -> None:
        self.segments: list[LineSegment] = self._build_segments()
        self.arcs: list[CircleArc] = self._build_arcs()
        self.keypoints: list[Keypoint] = self._build_keypoints()
        self._name_to_id = {k.name: k.id for k in self.keypoints}

    # ------------------------------------------------------------------ build
    @classmethod
    def from_config(cls, cfg: dict) -> "PitchTemplate":
        return cls(PitchDimensions(**cfg.get("dimensions", {})))

    def _y_pa(self) -> tuple[float, float]:
        d = self.dims
        return (d.width - d.penalty_area_width) / 2, (d.width + d.penalty_area_width) / 2

    def _y_ga(self) -> tuple[float, float]:
        d = self.dims
        return (d.width - d.goal_area_width) / 2, (d.width + d.goal_area_width) / 2

    def _arc_half_angle(self) -> float:
        """Half opening angle of the penalty arc outside the penalty area."""
        d = self.dims
        return math.degrees(math.acos((d.penalty_area_depth - d.penalty_spot_distance) / d.penalty_arc_radius))

    def _build_segments(self) -> list[LineSegment]:
        d = self.dims
        L, W = d.length, d.width
        (pa0, pa1), (ga0, ga1) = self._y_pa(), self._y_ga()
        segs = [
            LineSegment("touchline_T", (0, 0), (L, 0)),
            LineSegment("touchline_B", (0, W), (L, W)),
            LineSegment("goal_line_L", (0, 0), (0, W)),
            LineSegment("goal_line_R", (L, 0), (L, W)),
            LineSegment("halfway_line", (L / 2, 0), (L / 2, W)),
        ]
        for side, x0, sgn in (("L", 0.0, 1.0), ("R", L, -1.0)):
            xpa = x0 + sgn * d.penalty_area_depth
            xga = x0 + sgn * d.goal_area_depth
            segs += [
                LineSegment(f"{side}_penalty_area_side_T", (x0, pa0), (xpa, pa0)),
                LineSegment(f"{side}_penalty_area_front", (xpa, pa0), (xpa, pa1)),
                LineSegment(f"{side}_penalty_area_side_B", (x0, pa1), (xpa, pa1)),
                LineSegment(f"{side}_goal_area_side_T", (x0, ga0), (xga, ga0)),
                LineSegment(f"{side}_goal_area_front", (xga, ga0), (xga, ga1)),
                LineSegment(f"{side}_goal_area_side_B", (x0, ga1), (xga, ga1)),
            ]
        return segs

    def _build_arcs(self) -> list[CircleArc]:
        d = self.dims
        L, W = d.length, d.width
        a = self._arc_half_angle()
        return [
            CircleArc("centre_circle", (L / 2, W / 2), d.centre_circle_radius, 0.0, 360.0),
            CircleArc("L_penalty_arc", (d.penalty_spot_distance, W / 2), d.penalty_arc_radius, -a, a),
            CircleArc("R_penalty_arc", (L - d.penalty_spot_distance, W / 2), d.penalty_arc_radius, 180 - a, 180 + a),
        ]

    def _build_keypoints(self) -> list[Keypoint]:
        d = self.dims
        L, W = d.length, d.width
        (pa0, pa1), (ga0, ga1) = self._y_pa(), self._y_ga()
        pa, ga, ps = d.penalty_area_depth, d.goal_area_depth, d.penalty_spot_distance
        dy_arc = math.sqrt(d.penalty_arc_radius**2 - (pa - ps) ** 2)
        r = d.centre_circle_radius

        # Left half; the right half is its mirror image x -> L - x (same order).
        left = [
            ("CORNER_T", (0, 0), "intersection"),
            ("PA_GOALLINE_T", (0, pa0), "intersection"),
            ("GA_GOALLINE_T", (0, ga0), "intersection"),
            ("GA_GOALLINE_B", (0, ga1), "intersection"),
            ("PA_GOALLINE_B", (0, pa1), "intersection"),
            ("CORNER_B", (0, W), "intersection"),
            ("GA_FRONT_T", (ga, ga0), "intersection"),
            ("GA_FRONT_B", (ga, ga1), "intersection"),
            ("PENALTY_SPOT", (ps, W / 2), "spot"),
            ("PA_FRONT_T", (pa, pa0), "intersection"),
            ("PA_FRONT_GA_T", (pa, ga0), "on_line"),
            ("PA_ARC_T", (pa, W / 2 - dy_arc), "intersection"),
            ("PA_ARC_B", (pa, W / 2 + dy_arc), "intersection"),
            ("PA_FRONT_GA_B", (pa, ga1), "on_line"),
            ("PA_FRONT_B", (pa, pa1), "intersection"),
            ("ARC_APEX", (ps + d.penalty_arc_radius, W / 2), "tangent"),
        ]
        centre = [
            ("C_HALFWAY_T", (L / 2, 0), "intersection"),
            ("C_CIRCLE_T", (L / 2, W / 2 - r), "intersection"),
            ("C_CENTRE_SPOT", (L / 2, W / 2), "spot"),
            ("C_CIRCLE_B", (L / 2, W / 2 + r), "intersection"),
            ("C_HALFWAY_B", (L / 2, W), "intersection"),
            ("C_CIRCLE_L", (L / 2 - r, W / 2), "tangent"),
            ("C_CIRCLE_R", (L / 2 + r, W / 2), "tangent"),
        ]
        rows = [(f"L_{n}", xy, k) for n, xy, k in left]
        rows += centre
        rows += [(f"R_{n}", (L - xy[0], xy[1]), k) for n, xy, k in left]
        return [Keypoint(i, n, (float(xy[0]), float(xy[1])), k) for i, (n, xy, k) in enumerate(rows)]

    # ---------------------------------------------------------------- queries
    @property
    def elements(self) -> list[LineSegment | CircleArc]:
        return [*self.segments, *self.arcs]

    def keypoint_array(self) -> np.ndarray:
        """(K, 2) keypoint coordinates in metres, ordered by id."""
        return np.array([k.xy for k in self.keypoints], dtype=float)

    def keypoint_id(self, name: str) -> int:
        return self._name_to_id[name]

    def ids_by_kind(self, kinds) -> list[int]:
        """Ids of the keypoints whose kind is in `kinds` (e.g. a set from
        configs/calibration.yaml -> keypoint_sets)."""
        kinds = set(kinds)
        unknown = kinds - {"intersection", "spot", "tangent", "on_line"}
        if unknown:
            raise ValueError(f"unknown keypoint kind(s): {sorted(unknown)}")
        return [k.id for k in self.keypoints if k.kind in kinds]

    def flip_index(self) -> list[int]:
        """Keypoint permutation for a horizontal image flip (x -> L - x).

        Needed for flip augmentation: after flipping an image, keypoint i of the
        flipped image is keypoint flip_index[i] of the original one."""
        def mirror(name: str) -> str:
            if name.startswith("L_"):
                return "R_" + name[2:]
            if name.startswith("R_"):
                return "L_" + name[2:]
            return {"C_CIRCLE_L": "C_CIRCLE_R", "C_CIRCLE_R": "C_CIRCLE_L"}.get(name, name)

        return [self._name_to_id[mirror(k.name)] for k in self.keypoints]

    def polylines(self, step: float = 0.5) -> list[tuple[str, np.ndarray]]:
        """Every painted element as a dense polyline (metres)."""
        return [(e.name, e.sample(step)) for e in self.elements]

    def sample_points(self, step: float = 0.5) -> np.ndarray:
        """All painted lines as one (N, 2) point cloud in metres."""
        return np.concatenate([p for _, p in self.polylines(step)], axis=0)

    def elements_through(self, xy, tol: float = 1e-6) -> list[str]:
        """Names of the painted elements passing through a pitch point."""
        p = np.asarray(xy, float)
        return [e.name for e in self.elements if e.distance(p) <= tol]

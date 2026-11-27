"""Player tracking within a clip with ByteTrack (Zhang et al. 2022), via Ultralytics' BYTETracker.

ByteTrack associates detections frame to frame with a Kalman filter on the boxes and IoU
matching; unlike older trackers it also uses low-confidence detections in a second matching
stage, which keeps tracks alive through partial occlusions. It gives each player an id for as
long as they stay in view; a player who leaves the frame and comes back gets a new id
(re-identification is out of scope: per-player heatmaps cover the observed time only).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


class _Boxes:
    """Minimal results-like object for BYTETracker: conf, cls, xywh and boolean indexing."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, np.float32).ravel()
        self.cls = np.asarray(cls, np.float32).ravel()
        x1, y1, x2, y2 = self.xyxy.T
        self.xywh = np.column_stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]).astype(np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx) -> "_Boxes":
        return _Boxes(self.xyxy[idx], self.conf[idx], self.cls[idx])


class PlayerTracker:
    def __init__(self, fps: float = 25.0, track_high_thresh: float = 0.25, track_low_thresh: float = 0.1,
                 new_track_thresh: float = 0.25, track_buffer: int = 30, match_thresh: float = 0.8,
                 fuse_score: bool = True):
        from ultralytics.trackers.byte_tracker import BYTETracker

        args = SimpleNamespace(track_high_thresh=track_high_thresh, track_low_thresh=track_low_thresh,
                               new_track_thresh=new_track_thresh, track_buffer=int(track_buffer * fps / 30),
                               match_thresh=match_thresh, fuse_score=fuse_score)
        self.tracker = BYTETracker(args)

    def update(self, xyxy: np.ndarray, conf: np.ndarray) -> np.ndarray:
        """One frame of person boxes. Returns a track id per input box (-1 = not tracked)."""
        ids = np.full(len(conf), -1, int)
        out = self.tracker.update(_Boxes(xyxy, conf, np.zeros(len(conf))))
        for row in out:
            ids[int(row[-1])] = int(row[4])
        return ids

import numpy as np

from soccer_minimap.live.validation import match_points, paper_to_pitch, pitch_to_paper, rolls, still_segments


def _track():
    """Still at A for 2 s, roll to B in 1 s, still at B for 2 s, at 10 fps, with 1 cm noise and a gap."""
    rng = np.random.default_rng(0)
    A, B = np.array([20.0, 50.0]), np.array([50.0, 50.0])
    t = np.arange(0, 5.0, 0.1)
    xy = np.where(t[:, None] < 2.0, A, np.where(t[:, None] < 3.0, A + (B - A) * (t[:, None] - 2.0), B))
    xy = xy + rng.normal(0, 0.01, xy.shape)
    xy[5] = np.nan                                   # a frame without a measured ball
    return t, xy, A, B


def test_paper_pitch_round_trip():
    p = paper_to_pitch([[0, 0], [525, 340]], 200)
    assert np.allclose(p, [[0, 68], [105, 0]])
    assert np.allclose(pitch_to_paper(p, 200), [[0, 0], [525, 340]])


def test_still_segments_and_roll():
    t, xy, A, B = _track()
    segs = still_segments(t, xy, radius=0.5, min_duration=1.0)
    assert len(segs) == 2
    assert np.linalg.norm(segs[0]["xy"] - A) < 0.05 and np.linalg.norm(segs[1]["xy"] - B) < 0.05
    r = rolls(segs, t, speed=np.full(len(t), 30.0))
    assert len(r) == 1
    assert abs(r[0]["displacement"] - 30.0) < 0.1
    assert 0.9 <= r[0]["duration"] <= 1.3
    assert r[0]["filter_speed_median"] == 30.0


def test_an_outlier_frame_does_not_split_a_still_period():
    t = np.arange(0, 4.0, 0.1)
    xy = np.tile([30.0, 40.0], (len(t), 1))
    xy[20] = [33.0, 40.0]                            # one frame 3 m off (a finger on the ball)
    segs = still_segments(t, xy, radius=1.0, min_duration=1.0)
    assert len(segs) == 1 and segs[0]["t0"] == 0.0 and abs(segs[0]["t1"] - 3.9) < 1e-9


def test_match_points_ignores_extra_still_periods():
    t, xy, A, B = _track()
    segs = still_segments(t, xy, radius=0.5, min_duration=1.0)
    m = match_points(segs, [B + 0.2])                # one measured point, two still periods
    assert m[0]["segment"] == 1 and abs(m[0]["error"] - np.hypot(0.2, 0.2)) < 0.05
    assert match_points([], [A])[0]["segment"] is None

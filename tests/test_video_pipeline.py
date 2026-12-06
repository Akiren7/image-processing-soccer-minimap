import numpy as np

from soccer_minimap import video_pipeline as vp
from soccer_minimap.videoio import H264Writer


def test_read_frames_resamples_and_scales(tmp_path):
    path = tmp_path / "clip.mp4"
    w = H264Writer(path, 25.0, (320, 180))
    for i in range(50):                                 # 2 s at 25 fps
        w.write(np.full((180, 320, 3), i * 5, np.uint8))
    w.close()
    info = vp.probe(path)
    assert info["size"] == (320, 180) and abs(info["fps"] - 25) < 0.1
    frames = list(vp.read_frames(path, fps=10, width=160, start_s=0.5, max_s=1.0))
    assert len(frames) == 10
    assert frames[0].shape == (90, 160, 3)
    assert frames[-1].mean() > frames[0].mean()        # later frames are brighter


def test_fit_keeps_aspect_ratio():
    portrait = np.full((1920, 1080, 3), 200, np.uint8)
    out = vp._fit(portrait, 1280, 720)
    assert out.shape == (720, 1280, 3)
    cols = np.flatnonzero(out[360, :, 0] == 200)
    assert 400 <= len(cols) <= 410                      # 1080 * 720 / 1920 = 405 px wide, centred
    assert abs((cols[0] + cols[-1]) / 2 - 640) <= 1


def test_path_length_ignores_jitter_and_caps_speed():
    rng = np.random.default_rng(0)
    still = np.array([[50.0, 30.0]]) + rng.normal(0, 0.3, (250, 2))      # 10 s standing, 30 cm jitter
    assert vp.path_length(still, 25.0) < 3.0
    walk = np.column_stack([np.linspace(0, 20, 250), np.full(250, 30.0)])  # 20 m in 10 s
    assert abs(vp.path_length(walk, 25.0) - 20.0) < 1.0
    jump = np.r_[np.zeros((50, 2)), np.full((50, 2), 100.0)]              # 141 m teleport in 4 s
    assert vp.path_length(jump, 25.0) <= 10.0 * 4.0 + 1e-6


def test_frame_counts_rescale_to_processing_fps():
    assert vp._frames(25, 10) == 10
    assert vp._frames(2, 10) == 1
    assert vp._frames(10, 25) == 10


def test_retime_changes_the_frame_rate_not_the_frames(tmp_path):
    from soccer_minimap.videoio import retime

    path = tmp_path / "rec.mp4"
    w = H264Writer(path, 30.0, (160, 90))
    for i in range(30):
        w.write(np.full((90, 160, 3), i * 8, np.uint8))
    w.close()
    retime(path, 30.0, 12.0)                            # frames arrived at 12 fps
    info = vp.probe(path)
    assert abs(info["fps"] - 12) < 0.5 and abs(info["duration"] - 2.5) < 0.2
    assert len(list(vp.read_frames(path, fps=12, width=160, start_s=0, max_s=None))) >= 29   # fps rounding


def test_off_pitch_balls_drops_points_behind_the_lines():
    # image (px) -> pitch (m): 10 px per metre, pitch origin at image (100, 100); image 1400 x 900
    H = np.array([[0.1, 0, -10.0], [0, 0.1, -10.0], [0, 0, 1.0]])
    pts = np.array([[625, 440],      # centre spot (52.5, 34)
                    [90, 440],       # 1 m behind the goal line: kept with a 3 m margin
                    [625, 40],       # 6 m behind the far touchline (advertising boards)
                    [1200, 880]])    # (110, 78): outside
    off = vp.off_pitch_balls(pts, H, (1400, 900), 3.0)
    assert off.tolist() == [False, False, True, True]
    assert not vp.off_pitch_balls(pts, None, (1400, 900), 3.0).any()        # no homography: keep all
    assert vp.off_pitch_balls(np.zeros((0, 2)), H, (1400, 900), 3.0).shape == (0,)

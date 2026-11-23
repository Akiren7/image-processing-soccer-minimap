"""Ball tracking on a synthetic broadcast clip: a ground roll, a lofted pass (parabola, peak
~5 m) and another roll, seen by a camera 15 m high behind the near touchline."""
import numpy as np

from soccer_minimap.tracking.ball import DETECTED, LOST, ground_and_air, track_ball_image

FPS, W, HH = 25.0, 1920, 1080
G = 9.81


def camera():
    C = np.array([52.5, 98.0, 15.0])                    # x along the pitch, y towards the camera, z = height
    fwd = np.array([52.5, 34.0, 0.0]) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross([0, 0, 1.0], fwd)
    right /= np.linalg.norm(right)
    down = np.cross(right, fwd)
    R = np.vstack([right, down, fwd])
    K = np.array([[1500, 0, W / 2], [0, 1500, HH / 2], [0, 0, 1.0]])
    return K, R, C


def project(K, R, C, X):
    x = (K @ (R @ (np.asarray(X, float) - C).T)).T
    return x[:, :2] / x[:, 2:]


def trajectory():
    """(T, 3) ball positions and the flight mask (ball above 0.3 m)."""
    t = np.arange(150) / FPS
    P = np.zeros((150, 3))
    roll1 = t < 2
    P[roll1] = np.column_stack([30 + 8 * t[roll1], np.full(roll1.sum(), 40.0), np.zeros(roll1.sum())])
    fl = (t >= 2) & (t < 4)
    tau = t[fl] - 2
    P[fl] = np.column_stack([46 + 12 * tau, 40 - 6 * tau, G * tau - G * tau ** 2 / 2])   # lands at t = 4 s
    roll2 = t >= 4
    tau = t[roll2] - 4
    P[roll2] = np.column_stack([70 + 6 * tau, 28 - 3 * tau, np.zeros(roll2.sum())])
    return P, P[:, 2] > 0.3


def ground_homography(K, R, C):
    Hp2i = K @ np.column_stack([R[:, 0], R[:, 1], -R @ C])   # pitch plane z = 0 -> image
    return np.linalg.inv(Hp2i)


def synthetic_detections(img, rng):
    dets = []
    for t, (x, y) in enumerate(img):
        d = []
        if rng.random() > 0.1 and not (60 <= t < 66):                    # 10 % misses + a 6-frame gap
            d.append([x + rng.normal(0, 1), y + rng.normal(0, 1), rng.uniform(0.5, 0.9)])
        if rng.random() < 0.2:                                           # a far false positive
            d.append([rng.uniform(0, W), rng.uniform(300, HH), 0.35])
        dets.append(np.array(d).reshape(-1, 3))
    return dets


def test_image_track_bridges_gaps_and_ignores_false_positives():
    K, R, C = camera()
    P, _ = trajectory()
    img = project(K, R, C, P)
    tr = track_ball_image(synthetic_detections(img, np.random.default_rng(1)))
    known = tr.status != LOST
    assert known.mean() > 0.95
    assert (tr.status == DETECTED).sum() > 100
    err = np.linalg.norm(tr.xy_img[known] - img[known], axis=1)
    assert np.median(err) < 2.0 and err.max() < 25


def test_flight_detected_and_ground_shadow_corrected():
    K, R, C = camera()
    P, flight = trajectory()
    img = project(K, R, C, P)
    H = ground_homography(K, R, C)
    tr = track_ball_image(synthetic_detections(img, np.random.default_rng(2)))
    kicker, receiver = np.array([46.0, 40.5]), np.array([70.0, 28.5])
    t = np.arange(len(P)) / FPS
    players = [np.array([[10.0, 10.0], kicker if ti < 2.1 else [40, 50], receiver if ti > 3.9 else [80, 20]]) for ti in t]
    ground_and_air(tr, [H] * len(P), players, FPS, (W, HH))
    true_ground = P[:, :2]
    raw_err = np.linalg.norm(tr.xy_pitch - true_ground, axis=1)
    cor_err = np.linalg.norm(tr.ground_xy - true_ground, axis=1)
    assert np.nanmedian(raw_err[flight]) > 5                 # the problem: plain projection is far off in the air
    assert tr.in_air[flight].mean() > 0.8                    # most of the flight is recognised ...
    assert tr.in_air[~flight].mean() < 0.1                   # ... with few false alarms on the ground
    assert np.nanmedian(cor_err[flight]) < 1.5               # straight-line shadow fixes it
    assert np.nanmax(cor_err[flight]) < 4
    assert np.nanmedian(cor_err[~flight]) < 0.5              # ground frames untouched

"""Tabletop live mode on synthetic phone images: a printed pitch seen from 45 cm above the table
(1:200, so 90 'pitch metres'), red / blue pawns and an orange ball one radius above the paper."""
import cv2
import numpy as np

from soccer_minimap.config import load_config
from soccer_minimap.live.tabletop import TabletopSession, find_blobs, pitch_region
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate

W, HH, SCALE = 1280, 720, 200.0
CFG = load_config("tabletop")["live"]


def camera():
    C = np.array([52.5, 68.0 + 60.0, 90.0])
    fwd = np.array([52.5, 34.0, 0.0]) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross([0, 0, 1.0], fwd)
    right /= np.linalg.norm(right)
    down = np.cross(right, fwd)
    R = np.vstack([right, down, fwd])
    K = np.array([[1100, 0, W / 2], [0, 1100, HH / 2], [0, 0, 1.0]])
    return K, R, C


def project(cam, X):
    K, R, C = cam
    x = (K @ (R @ (np.atleast_2d(np.asarray(X, float)) - C).T)).T
    return x[:, :2] / x[:, 2:]


def render(cam, pawns, ball=None):
    """pawns: list of (colour, (x, y)) in pitch m; ball: (x, y) ground position."""
    K, R, C = cam
    Hp2i = K @ np.column_stack([R[:, 0], R[:, 1], -R @ C])          # pitch plane -> image
    rnd = MinimapRenderer(PitchTemplate(), scale_px_per_m=10, margin_m=6, grass_bgr=(60, 139, 46))
    top = rnd.draw_pitch()
    S = np.array([[1 / rnd.scale, 0, -rnd.margin], [0, 1 / rnd.scale, -rnd.margin], [0, 0, 1]])  # top px -> pitch m
    img = cv2.warpPerspective(top, Hp2i @ S, (W, HH), borderValue=(150, 150, 150))
    bgr = {"red": (40, 40, 200), "blue": (200, 80, 30)}
    for colour, (x, y) in pawns:
        base, tip = project(cam, [[x, y, 0.0], [x, y, 6.0]])           # 3 cm pawn = 6 pitch m
        half = np.array([7.0, 0.0])
        poly = np.round([base - half, base + half, tip + half * 0.6, tip - half * 0.6]).astype(np.int32)
        cv2.fillPoly(img, [poly], bgr[colour])
    if ball is not None:
        r_m = CFG["ball_diameter_mm"] / 2 * SCALE / 1000
        c, edge = project(cam, [[ball[0], ball[1], r_m], [ball[0] + r_m, ball[1], r_m]])
        cv2.circle(img, tuple(np.round(c).astype(int)), int(round(np.linalg.norm(edge - c))), (0, 140, 255), -1)
    return img, np.linalg.inv(Hp2i)


def test_blobs_and_pawn_positions():
    cam = camera()
    pawns = [("red", (30.0, 20.0)), ("red", (60.0, 50.0)), ("blue", (75.0, 30.0)), ("blue", (45.0, 60.0))]
    img, H = render(cam, pawns, ball=(52.5, 34.0))
    blobs = find_blobs(img, CFG["colors"], pitch_region(H, (W, HH)))
    assert len(blobs["red"]) == 2 and len(blobs["blue"]) == 2 and len(blobs["ball"]) == 1
    sess = TabletopSession(H, (W, HH), CFG, SCALE)
    st = sess.step(img, 0.0)
    got = {c: sorted(map(tuple, np.round([p for (cc, _), p in st.pawns.items() if cc == c], 1))) for c in ("red", "blue")}
    for colour, xy in pawns:
        d = min(np.hypot(xy[0] - g[0], xy[1] - g[1]) for g in got[colour])
        assert d < 1.0, (colour, xy, got[colour])


def test_ball_height_correction_and_speed():
    cam = camera()
    sess = None
    raw_err, cor_err, speeds = [], [], []
    for k in range(30):                                   # ball rolling at 8 m/s (pitch scale), 30 fps
        t = k / 30
        pos = np.array([30.0 + 8 * t, 40.0])
        img, H = render(cam, [("red", (20.0, 20.0))], ball=pos)
        if sess is None:
            sess = TabletopSession(H, (W, HH), CFG, SCALE)
        st = sess.step(img, t)
        from soccer_minimap.geometry import apply_homography
        b = find_blobs(img, CFG["colors"], sess.region)["ball"][0]
        raw = apply_homography(H, b.centroid[None])[0]
        raw_err.append(np.linalg.norm(raw - pos))
        cor_err.append(np.linalg.norm(st.ball - pos))
        if k >= 10:
            speeds.append(st.ball_speed)
    assert np.median(raw_err) > 2.0                       # the plain projection lands metres behind the ball
    assert np.median(cor_err) < 0.8
    assert abs(np.median(speeds) - 8.0) < 1.0


def test_pawn_ids_survive_a_hidden_frame():
    cam = camera()
    sess = None
    ids = []
    for k in range(10):
        pawns = [("red", (30.0 + k, 20.0)), ("red", (70.0 - k, 50.0))]
        if k == 5:
            pawns = pawns[:1]                                 # second pawn hidden by a hand
        img, H = render(cam, pawns)
        sess = sess or TabletopSession(H, (W, HH), CFG, SCALE)
        st = sess.step(img, k / 30)
        ids.append(sorted(pid for (c, pid) in st.pawns if c == "red"))
    assert all(i == [1, 2] for i in ids)                     # no new ids, the hidden pawn kept its id
    assert 3.0 < sess.distance(("red", 1)) < 9.5          # moved 9 m (the moving average trims the ends)

"""Tabletop live mode on synthetic phone images: a printed pitch seen from 45 cm above the table
(1:200, so 90 'pitch metres'), red / blue pawns and an orange ball one radius above the paper."""
import cv2
import numpy as np

from soccer_minimap.config import load_config
from soccer_minimap.live.tabletop import TabletopSession, find_blobs, load_live_config, pitch_region
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate

W, HH, SCALE = 1280, 720, 200.0
NO_FILE = "configs/__no_colour_file__.yaml"                    # ignore a local tuned colour file
CFG = load_live_config(colors_file=NO_FILE)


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


def render(cam, pawns, ball=None, ball_bgr=(0, 140, 255)):
    """pawns: list of (colour, (x, y)) in pitch m; ball: (x, y) ground position."""
    K, R, C = cam
    Hp2i = K @ np.column_stack([R[:, 0], R[:, 1], -R @ C])          # pitch plane -> image
    rnd = MinimapRenderer(PitchTemplate(), scale_px_per_m=10, margin_m=6, grass_bgr=(60, 139, 46))
    top = rnd.draw_pitch()
    S = np.array([[1 / rnd.scale, 0, -rnd.margin], [0, 1 / rnd.scale, -rnd.margin], [0, 0, 1]])  # top px -> pitch m
    img = cv2.warpPerspective(top, Hp2i @ S, (W, HH), borderValue=(150, 150, 150))
    bgr = {"red": (40, 40, 200), "blue": (200, 80, 30)}
    r_p, h_p = CFG["pawn_diameter_mm"] / 2 * SCALE / 1000, CFG["pawn_height_mm"] * SCALE / 1000
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    for colour, (x, y) in pawns:                                       # pawn = vertical cylinder
        ring = np.column_stack([x + r_p * np.cos(a), y + r_p * np.sin(a)])
        pts = project(cam, np.vstack([np.column_stack([ring, np.zeros(24)]), np.column_stack([ring, np.full(24, h_p)])]))
        cv2.fillPoly(img, [cv2.convexHull(np.round(pts).astype(np.int32))], bgr[colour])
    if ball is not None:
        r_m = CFG["ball_diameter_mm"] / 2 * SCALE / 1000
        c, edge = project(cam, [[ball[0], ball[1], r_m], [ball[0] + r_m, ball[1], r_m]])
        cv2.circle(img, tuple(np.round(c).astype(int)), int(round(np.linalg.norm(edge - c))), ball_bgr, -1)
    return img, np.linalg.inv(Hp2i)


def test_blobs_and_pawn_positions():
    cam = camera()
    pawns = [("red", (30.0, 20.0)), ("red", (60.0, 50.0)), ("blue", (75.0, 30.0)), ("blue", (45.0, 60.0))]
    img, H = render(cam, pawns, ball=(52.5, 34.0))
    blobs = find_blobs(img, CFG["colors"], pitch_region(H, (W, HH)))
    assert len(blobs["red"]) == 2 and len(blobs["blue"]) == 2 and len(blobs["ball"]) == 1
    sess = TabletopSession(H, (W, HH), CFG, SCALE)
    for k in range(CFG["pawn_min_hits"]):                 # a pawn is shown after min_hits frames
        st = sess.step(img, k / 30)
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
    n0 = CFG["pawn_min_hits"]
    for k in range(n0 + 10):
        pawns = [("red", (30.0 + k, 20.0)), ("red", (70.0 - k, 50.0))]
        if k == n0 + 5:
            pawns = pawns[:1]                                 # second pawn hidden by a hand
        img, H = render(cam, pawns)
        sess = sess or TabletopSession(H, (W, HH), CFG, SCALE)
        st = sess.step(img, k / 30)
        ids.append(sorted(pid for (c, pid) in st.pawns if c == "red"))
    assert all(i == [] for i in ids[:n0 - 1])                # not shown before it is confirmed
    assert all(i == [1, 2] for i in ids[n0 - 1:])            # no new ids, the hidden pawn kept its id
    assert 3.0 < sess.distance(("red", 1)) < 10.5         # moved 10 m after confirmation (moving average trims)


# --- filters added after the first A4 test (28 Nov) ------------------------------------------
from soccer_minimap.live.tabletop import (Blob, PawnTracker, bounds_from_ranges, fit_hsv_bounds,  # noqa: E402
                                          load_live_config, merge_fragments, overlap_fraction,
                                          ranges_from_bounds)


def test_expected_sizes_match_the_rendered_pawn_and_ball():
    """The camera recovered from H predicts the pixel area of a pawn / ball at its ground point."""
    cam = camera()
    img, H = render(cam, [("red", (30.0, 20.0)), ("blue", (75.0, 50.0))], ball=(52.5, 34.0))
    sess = TabletopSession(H, (W, HH), CFG, SCALE)
    raw = find_blobs(img, CFG["colors"], sess.region)
    for colour, kind in (("red", "pawn"), ("blue", "pawn"), ("ball", "ball")):
        (b, g, ratio), = sess._gate(raw[colour], kind)
        assert 0.8 < ratio < 1.25, (colour, ratio)


def _blob(x0, y0, x1, y1, label="red"):
    a = float((x1 - x0 + 1) * (y1 - y0 + 1))
    return Blob(label, np.array([(x0 + x1) / 2, (y0 + y1) / 2]), np.array([(x0 + x1) / 2, y1]), a,
                np.array([x0, y0, x1, y1], float))


def test_merge_fragments_and_overlap():
    parts = [_blob(100, 100, 119, 129), _blob(100, 133, 119, 160), _blob(300, 100, 310, 110)]
    out = merge_fragments(parts, 5)                       # first two 3 px apart -> one pawn
    assert len(out) == 2
    big = out[0]
    assert big.bbox.tolist() == [100, 100, 119, 160] and big.bottom[1] == 160
    assert big.area == parts[0].area + parts[1].area
    assert len(merge_fragments(parts, 2)) == 3
    assert overlap_fraction(np.array([0, 0, 9, 9]), np.array([5, 5, 14, 14])) == 0.25
    assert overlap_fraction(np.array([0, 0, 9, 9]), np.array([20, 20, 30, 30])) == 0.0


def test_tracker_confirms_only_persistent_pawns():
    tr = PawnTracker(max_dist_m=8, max_missing=30, min_hits=5, tentative_missing=2)
    shown = []
    for k in range(12):
        pts = [[30.0 + 0.5 * k, 20.0]]
        if k in (3, 7):
            pts.append([80.0, 10.0 + k])                  # one-frame hand fragments
        shown.append(sorted(tr.update(np.array(pts))))
    assert shown[:4] == [[]] * 4 and all(s == [1] for s in shown[4:])
    assert tr.next_id == 2                                # the fragments never got an id


def test_ball_ignores_a_far_distractor_and_red_on_ball():
    cam = camera()
    sess, picked = None, []
    for k in range(20):
        t = k / 30
        pos = np.array([30.0 + 6 * t, 40.0])
        img, H = render(cam, [], ball=pos)
        if k == 12:                                       # an orange blob of ball size far away (one frame)
            img2, _ = render(cam, [], ball=(85.0, 15.0))
            far = np.any(img2 != render(cam, [])[0], axis=2)
            img[far] = img2[far]
        sess = sess or TabletopSession(H, (W, HH), CFG, SCALE)
        st = sess.step(img, t)
        picked.append(np.linalg.norm(st.ball - pos))
        assert not st.blobs["red"]                        # the orange ball is never a red pawn
    assert max(picked[5:]) < 2.0


def test_hsv_helpers():
    r = ranges_from_bounds(170, 6, 120, 255, 70, 255)     # red wraps around H = 0
    assert len(r) == 2 and bounds_from_ranges(r) == (170, 6, 120, 255, 70, 255)
    assert bounds_from_ranges(CFG["colors"]["blue"]["ranges"]) == (100, 130, 120, 255, 30, 255)
    h_lo, h_hi, s_lo, _, v_lo, _ = fit_hsv_bounds([[2, 200, 150], [176, 180, 120]])
    assert (h_lo, h_hi) == (168, 10) and s_lo == 120 and v_lo == 40
    assert fit_hsv_bounds([[110, 200, 100]])[:2] == (102, 118)


def test_colour_override_file(tmp_path):
    f = tmp_path / "colors.yaml"
    f.write_text("colors:\n  ball:\n    ranges: [[[5, 100, 100], [15, 255, 255]]]\n    min_area: 99\n", encoding="utf-8")
    live = load_live_config(colors_file=f)                  # an old plain "ball" entry = orange
    assert live["colors"]["ball"]["min_area"] == 99 and live["colors"]["ball"]["max_area"] == CFG["colors"]["ball"]["max_area"]
    assert live["colors"]["red"] == CFG["colors"]["red"]


def test_white_ball_on_the_lines():
    """A white ball on the halfway line at the centre spot: the opening wipes the lines, keeps the ball."""
    cam = camera()
    live = load_live_config(colors_file=NO_FILE, ball_color="white")
    live["line_width_mm"] = 3.0
    pos = np.array([52.5, 34.0])
    img, H = render(cam, [("red", (20.0, 20.0))], ball=pos, ball_bgr=(245, 245, 245))
    sess = TabletopSession(H, (W, HH), live, SCALE)
    assert sess.ball_kernel["ok"] and sess.ball_kernel["ksize"] >= 5
    st = sess.step(img, 0.0)
    assert st.ball_measured and np.linalg.norm(st.ball - pos) < 1.0
    plain = {"ball": {k: v for k, v in live["colors"]["ball"].items() if k != "open_ksize"}}
    lines = find_blobs(img, plain, sess.region)["ball"]
    assert lines[0].area > 3 * sess.expected_ball(pos)[0]   # without the opening the lines are one big blob


def test_ball_colour_file_entries(tmp_path):
    f = tmp_path / "colors.yaml"
    f.write_text("colors:\n  ball_orange:\n    min_area: 11\n  ball_white:\n    min_area: 22\n", encoding="utf-8")
    assert load_live_config(colors_file=f)["colors"]["ball"]["min_area"] == 11
    white = load_live_config(colors_file=f, ball_color="white")["colors"]["ball"]
    assert white["min_area"] == 22 and white["remove_lines"]


# --- 3 Dec recordings: red pawns dropped, pawns merged, ids lost under the hand -----------------
def test_merge_keeps_two_pawns_apart_but_joins_a_split_pawn():
    lim = (30, 75)                                        # 1.5 x a 20 x 50 px pawn
    two = [_blob(100, 100, 119, 149), _blob(122, 110, 141, 159)]      # two pawns 2 px apart
    assert len(merge_fragments(two, 6, lim)) == 2
    assert len(merge_fragments(two, 6)) == 1              # without the size cap they became one
    split = [_blob(102, 100, 117, 115), _blob(100, 119, 119, 149)]    # head and body, 3 px apart
    (one,) = merge_fragments(split, 6, lim)
    assert one.bbox.tolist() == [100, 100, 119, 149]


def test_red_pawn_with_orange_highlights_is_kept_and_the_ball_is_not_red():
    cam = camera()
    img, H = render(cam, [("red", (40.0, 30.0))], ball=(70.0, 40.0))
    sess = TabletopSession(H, (W, HH), CFG, SCALE)
    b = find_blobs(img, CFG["colors"], sess.region)["red"][0]
    x0, y0, x1, y1 = b.bbox.astype(int)
    for y in range(y0 + 3, y1 - 3, 9):                    # orange specks on the pawn's bright edge
        cv2.circle(img, (x1 - 1, y), 2, (0, 140, 255), -1)
    for k in range(CFG["pawn_min_hits"]):
        st = sess.step(img, k / 30)
    assert len(st.blobs["red"]) == 1 and len(st.pawns) == 1
    assert np.linalg.norm(st.pawns[("red", 1)] - [40.0, 30.0]) < 1.0


def test_shaded_ball_turns_red_but_is_still_the_ball():
    cam = camera()
    pawn, sess = (40.0, 30.0), None
    for k in range(CFG["pawn_min_hits"] + 2):
        pos = np.array([60.0 + k, 40.0])
        img, H = render(cam, [("red", pawn)], ball=pos, ball_bgr=(14, 25, 130))   # shaded: HSV (3, 228, 130), red range
        sess = sess or TabletopSession(H, (W, HH), CFG, SCALE)
        st = sess.step(img, k / 30)
    assert st.ball_measured and np.linalg.norm(st.ball - pos) < 1.0
    assert len(st.blobs["red"]) == 1 and list(st.pawns) == [("red", 1)]
    assert np.linalg.norm(st.pawns[("red", 1)] - pawn) < 1.0


def test_red_pawn_lying_on_its_side_stays_a_pawn():
    # ball-shaped but with the pawns' hue (0): a knocked-over red pawn, not the shaded ball
    cam = camera()
    img, H = render(cam, [], ball=(60.0, 40.0), ball_bgr=(40, 40, 200))
    sess = TabletopSession(H, (W, HH), CFG, SCALE)
    for k in range(CFG["pawn_min_hits"]):
        st = sess.step(img, k / 30)
    assert not st.ball_measured and len(st.blobs["red"]) == 1


def test_roster_keeps_ids_when_a_pawn_is_carried():
    tr = PawnTracker(max_dist_m=8, max_missing=3, min_hits=3, tentative_missing=2, roster=2, takeover_hits=5,
                     settle_m=1.5)
    a, b = np.array([20.0, 20.0]), np.array([60.0, 40.0])
    for _ in range(3):
        shown = tr.update(np.array([a, b]))
    assert sorted(shown) == [1, 2]
    for _ in range(10):                                   # pawn 2 lifted: hidden much longer than max_missing
        shown = tr.update(np.array([a]))
    assert sorted(shown) == [1, 2] and np.allclose(shown[2]["pos"], b)   # kept at its last position
    for k in range(12):                                   # fingers moving about: never take the id
        shown = tr.update(np.array([a, [80.0 + 3 * k, 10.0]]))
    assert sorted(shown) == [1, 2] and np.allclose(shown[2]["pos"], b)
    for _ in range(3):
        tr.update(np.array([a]))                          # the moving fragment's track dies
    c = np.array([90.0, 55.0])                            # put down 30 m away
    for _ in range(5):
        shown = tr.update(np.array([a, c]))
    assert sorted(shown) == [1, 2] and np.allclose(shown[2]["pos"], c)
    assert tr.next_id == 3                                # never a third id


def test_carried_pawn_found_in_the_hand_takes_over_once_put_down():
    tr = PawnTracker(max_dist_m=8, max_missing=3, min_hits=3, tentative_missing=2, roster=2, takeover_hits=5,
                     settle_m=1.5)
    a, b = np.array([20.0, 20.0]), np.array([60.0, 40.0])
    for _ in range(3):
        tr.update(np.array([a, b]))
    for _ in range(4):
        tr.update(np.array([a]))                          # pawn 2 lifted
    for x in (90.0, 86.0, 82.0):                          # seen while still moving in the hand ...
        tr.update(np.array([a, [x, 50.0]]))
    for _ in range(5):                                    # ... then put down at (80, 50)
        shown = tr.update(np.array([a, [80.0, 50.0]]))
    assert sorted(shown) == [1, 2] and np.allclose(shown[2]["pos"], [80.0, 50.0])


def test_distance_ignores_a_wobbling_pawn():
    rng = np.random.default_rng(0)
    sess = TabletopSession(render(camera(), [])[1], (W, HH), CFG, SCALE)
    sess.paths[("red", 1)] = list(np.array([50.0, 30.0]) + rng.normal(0, 0.25, (300, 2)))
    assert sess.distance(("red", 1)) < 1.0
    sess.paths[("red", 2)] = [np.array([10.0 + 0.5 * k, 30.0]) for k in range(41)]     # 20 m in a line
    assert 18.5 < sess.distance(("red", 2)) <= 20.0


def test_view_has_both_team_heatmaps_and_the_ball():
    from soccer_minimap.live.tabletop_view import draw, heatmap_panels
    cam = camera()
    sess, cache, renderer = None, {}, MinimapRenderer(PitchTemplate(), scale_px_per_m=6, margin_m=4)
    for k in range(CFG["pawn_min_hits"] + 4):
        img, H = render(cam, [("red", (30.0, 20.0)), ("blue", (75.0, 50.0))], ball=(52.5 + k, 34.0))
        sess = sess or TabletopSession(H, (W, HH), CFG, SCALE)
        st = sess.step(img, k / 10)
        view = draw(img, H, st, sess, renderer, PitchTemplate(), "10 fps", [], cache)
    assert view.shape[0] == HH and view.shape[1] > W
    assert sess.ball_heat.counts.sum() > 0.9               # seconds the ball was measured
    assert {k[0] for k in sess.heat} == {"red", "blue"}
    assert set(heatmap_panels(sess, renderer)) == {"red", "blue", "ball"}

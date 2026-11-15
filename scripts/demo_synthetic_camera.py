"""Synthetic sanity check of the geometry chain (no dataset needed).

1. A virtual broadcast camera (pinhole model, known pose) looks at the pitch model,
   so the ground-truth homography H_gt (image px -> pitch m) is known exactly.
2. The pitch lines and a few "players" are rendered into a 1280x720 camera image.
3. The visible pitch keypoints are perturbed with Gaussian pixel noise and H is
   re-estimated from them (DLT, cv2.findHomography) - this mimics an imperfect detector.
4. Player foot points are projected with the estimated H and compared with the truth
   -> position error in metres (the project's main metric), for several noise levels.

Outputs results/debug/synthetic_demo.png (camera view + minimap).
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np

from soccer_minimap.config import REPO_ROOT
from soccer_minimap.geometry import apply_homography
from soccer_minimap.io import imwrite
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate, overlay_template_on_image

W_IMG, H_IMG = 1280, 720


def look_at_camera(cam_pos, target, focal):
    """Projection matrix P = K [R | t] of a pinhole camera.

    World frame = pitch frame: x along the length, y along the width (towards the
    near touchline), z pointing down (right-handed), so 'up' is -z."""
    C, T = np.asarray(cam_pos, float), np.asarray(target, float)
    z_c = (T - C) / np.linalg.norm(T - C)
    x_c = np.cross(z_c, [0.0, 0.0, -1.0])
    x_c /= np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)
    R = np.stack([x_c, y_c, z_c])
    K = np.array([[focal, 0, W_IMG / 2], [0, focal, H_IMG / 2], [0, 0, 1.0]])
    return K @ np.hstack([R, (-R @ C)[:, None]])


def project(P, pts3d):
    ph = np.hstack([pts3d, np.ones((len(pts3d), 1))]) @ P.T
    return ph[:, :2] / ph[:, 2:3]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", type=float, nargs=3, default=[52.5, 106.0, -20.0], help="camera position (m), z<0 is up")
    ap.add_argument("--target", type=float, nargs=3, default=[35.0, 30.0, 0.0], help="look-at point on the pitch (m)")
    ap.add_argument("--focal", type=float, default=1500.0, help="focal length (px); larger = zoomed in")
    ap.add_argument("--noise", type=float, nargs="+", default=[0.5, 1.0, 2.0, 5.0], help="keypoint noise sigma (px)")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    tpl = PitchTemplate()
    P = look_at_camera(args.cam, args.target, args.focal)
    H_pitch_to_img = P[:, [0, 1, 3]]                  # plane z = 0
    H_gt = np.linalg.inv(H_pitch_to_img)              # internal convention: image -> pitch

    # --- render the camera view (grass + lines warped from the minimap) ------------
    mm = MinimapRenderer(tpl, scale_px_per_m=10, margin_m=6, line_thickness=3)
    S = np.array([[mm.scale, 0, mm.margin * mm.scale], [0, mm.scale, mm.margin * mm.scale], [0, 0, 1]])
    cam = cv2.warpPerspective(mm.draw_pitch(), H_pitch_to_img @ np.linalg.inv(S), (W_IMG, H_IMG),
                              borderValue=(90, 90, 90))

    # --- players: random positions inside the visible area -----------------------
    players = []
    while len(players) < 14:
        p = rng.uniform([2, 2], [103, 66])
        u, v = apply_homography(H_pitch_to_img, p)[0]
        if 40 < u < W_IMG - 40 and 80 < v < H_IMG - 10:
            players.append(p)
    players = np.array(players)
    teams = np.arange(len(players)) % 2
    team_bgr = [(40, 40, 220), (220, 120, 30)]
    for p, t in sorted(zip(players, teams), key=lambda z: z[0][1]):  # far players first
        foot, head = project(P, np.array([[p[0], p[1], 0.0], [p[0], p[1], -1.8]]))
        h = foot[1] - head[1]
        x0, x1 = int(foot[0] - 0.2 * h), int(foot[0] + 0.2 * h)
        cv2.rectangle(cam, (x0, int(head[1])), (x1, int(foot[1])), team_bgr[t], -1)

    # --- visible keypoints -> noisy correspondences -> estimated H ---------------
    kp_m = tpl.keypoint_array()
    kp_px = apply_homography(H_pitch_to_img, kp_m)
    vis = (kp_px[:, 0] >= 0) & (kp_px[:, 0] < W_IMG) & (kp_px[:, 1] >= 0) & (kp_px[:, 1] < H_IMG)
    print(f"visible keypoints: {vis.sum()} / {len(kp_m)}")

    print(f"\n{'noise (px)':>10} | {'mean err (m)':>12} | {'median (m)':>10} | {'p95 (m)':>8} | invalid")
    H_show = None
    for sigma in args.noise:
        errs = []
        for _ in range(args.trials):
            noisy = kp_px[vis] + rng.normal(0, sigma, (vis.sum(), 2))
            H_est, _ = cv2.findHomography(noisy, kp_m[vis], 0)
            est = apply_homography(H_est, apply_homography(H_pitch_to_img, players),
                                   ref=(W_IMG / 2, H_IMG - 1))  # bottom-centre pixel is always grass
            errs.append(np.linalg.norm(est - players, axis=1))
        errs = np.concatenate(errs)
        # NaN = the point fell beyond the estimated horizon (w <= 0): a calibration
        # failure for that point. Counted and reported, not silently dropped.
        bad = ~np.isfinite(errs)
        e = errs[~bad]
        print(f"{sigma:>10.1f} | {e.mean():>12.3f} | {np.median(e):>10.3f} | {np.percentile(e, 95):>8.3f} | "
              f"{bad.sum()}/{len(errs)}")
        if H_show is None or sigma == 2.0:
            H_show = H_est

    # --- visualisation: estimated H overlay + minimap (truth vs estimate) --------
    view = overlay_template_on_image(cam, H_show, tpl, color=(0, 0, 255), thickness=1)
    for (u, v), ok in zip(kp_px, vis):
        if ok:
            cv2.circle(view, (int(u), int(v)), 4, (0, 255, 255), -1)
    est_players = apply_homography(H_show, apply_homography(H_pitch_to_img, players))
    r = MinimapRenderer(tpl, scale_px_per_m=H_IMG / 76, margin_m=4)
    m = r.draw_pitch()
    m = r.draw_points(m, players, colors=[(255, 255, 255)] * len(players), radius=8)
    m = r.draw_points(m, est_players, colors=[team_bgr[t] for t in teams], radius=5)
    m = cv2.resize(m, (int(m.shape[1] * H_IMG / m.shape[0]), H_IMG))
    out = np.hstack([view, m])
    cv2.putText(out, "camera view: red = pitch lines projected with estimated H, yellow = keypoints",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, "minimap: white = true position, colour = estimated", (W_IMG + 10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    path = REPO_ROOT / "results" / "debug" / "synthetic_demo.png"
    imwrite(path, out)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()

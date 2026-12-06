"""Browser app for the demos (Gradio): a photo / frame (M1 + minimap) or a video (minimap + heatmaps).

  python app/photo_demo_app.py            # opens http://127.0.0.1:7860 in the browser
  python app/photo_demo_app.py --share    # temporary public link (automatic in Colab)

Windows: double-click run_photo_demo.bat in the repository root.
The same functions as scripts/demo_photo.py (src/soccer_minimap/photo_demo.py); every run
also writes the full 2 x 2 figure to results/debug/photo_demo/app/.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")    # no usage statistics to Gradio
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works without `pip install -e .` (Colab)

import cv2
import gradio as gr

from soccer_minimap import photo_demo as pd
from soccer_minimap import video_pipeline as vp
from soccer_minimap.config import REPO_ROOT, load_config
from soccer_minimap.io import imread, imwrite
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate

OUT_DIR = REPO_ROOT / "results" / "debug" / "photo_demo" / "app"
GSR_ROOT = REPO_ROOT / "data" / "soccernet_gsr"
TUNING_CLIPS = ("SNGS-022", "SNGS-040", "SNGS-087")       # parameters were tuned on these
VIDEO_OUT = REPO_ROOT / "data" / "demo_samples" / "tested"   # processed videos (data/: never committed)
SAMPLES = REPO_ROOT / "data" / "demo_samples" / "videos"    # scripts/make_demo_samples.py

TPL = PitchTemplate()
RENDERER = MinimapRenderer.from_config(TPL, load_config("pitch"))
DET_CFG = load_config("detection")
M1_DEFAULTS = load_config("calibration")["m1"]
BALL_CFG = load_config("tracking")["ball"]
_detector = None
_video_detectors = {}


def get_detector():
    global _detector
    if _detector is None:
        from soccer_minimap.detection.yolo_detector import YoloDetector
        _detector = YoloDetector.from_config(DET_CFG)
    return _detector


def rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def summary_markdown(name, img, out, mode_text, frame_is_gsr):
    res = out["res"]
    if res["H"] is not None:
        verdict = f"### ✅ Homography accepted (score {res['score']:.0f})"
    elif res["H_best"] is not None:
        verdict = (f"### ❌ Rejected: score {res['score']:.0f} < min_score "
                   f"(blue = best guess, not used)")
    else:
        verdict = "### ❌ No homography hypothesis (too few pitch lines found)"
    lines = pd.summary_lines(name, img.shape, out, mode_text)
    legend = ["", "**Overlay:** red = pitch model drawn with M1's homography, blue = rejected best guess, "
              "yellow boxes = people, orange box = ball"
              + (", yellow lines = annotated pitch lines" if frame_is_gsr else ""),
              "**Minimap:** shaded = area the camera sees, yellow = projected feet, orange = ball"
              + (", white rings = annotated positions" if frame_is_gsr else "")]
    return verdict + "\n\n" + "\n".join(f"- {t.strip()}" for t in lines) + "\n" + "\n\n".join(legend)


def run(img, name, frame, mode, players, prior, min_score, hough, person_conf, ball_conf):
    cfg, mode_text = pd.m1_config(mode, prior, min_score, hough)
    detector = get_detector() if players else None
    out = pd.analyze(img, cfg, TPL, detector, DET_CFG, frame, person_conf, ball_conf)
    res, dets, gsr = out["res"], out["dets"], out["gsr"]
    fig = pd.make_figure(name, img, out, mode_text, RENDERER, TPL)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = OUT_DIR / (re.sub(r"[^\w.-]+", "_", Path(name).stem) + "_m1.jpg")
    imwrite(fig_path, fig)
    return (rgb(pd.panel_overlay(img, res, TPL, dets, gsr, label=False)),
            rgb(pd.panel_minimap(RENDERER, res, img.shape, dets, gsr, label=False)),
            rgb(pd.panel_lines(res, label=False)),
            summary_markdown(name, img, out, mode_text, gsr is not None),
            str(fig_path))


def run_upload(path, mode, players, prior, min_score, hough, person_conf, ball_conf):
    if not path:
        raise gr.Error("Load an image first (drag and drop, paste with Ctrl+V or use the webcam).")
    img = imread(path)
    if img is None:
        raise gr.Error("Cannot read this image. iPhone HEIC photos: convert to JPG first.")
    return run(img, Path(path).name, None, mode, players, prior, min_score, hough, person_conf, ball_conf)


def run_gsr(split, clip, frame_no, players, prior, min_score, hough, person_conf, ball_conf):
    from soccer_minimap.datasets.soccernet_gsr import GSRSequence, download_sequence

    clip = (clip or "").strip().upper()
    if not re.fullmatch(r"SNGS-\d{3}", clip):
        raise gr.Error("Clip name like SNGS-045.")
    n = int(frame_no or 1)
    if not 1 <= n <= 750:
        raise gr.Error("Frame number must be between 1 and 750.")
    try:
        seq = GSRSequence(download_sequence(clip, split, frames=[n], verbose=False))
    except Exception as e:                      # unknown clip, no network ...
        raise gr.Error(f"Could not fetch {clip} ({split}): {e}")
    idx = [i for i, f in enumerate(seq.frames) if f.frame == n]
    if not idx:
        raise gr.Error(f"Frame {n} of {clip} is not available.")
    i = idx[0]
    # SoccerNet frames are broadcast frames: always broadcast mode
    return run(seq.image(i), f"{clip} frame {n}", seq.frames[i], "broadcast", players, prior,
               min_score, hough, person_conf, ball_conf)


def get_video_detector(finetuned: bool):
    if finetuned not in _video_detectors:
        _video_detectors[finetuned] = vp.make_detector(DET_CFG, finetuned)
    return _video_detectors[finetuned]


def sample_videos():
    return sorted(p.name for p in SAMPLES.glob("*.mp4")) if SAMPLES.exists() else []


def video_markdown(res, name, weights) -> str:
    s = vp.summary(res)
    rows = sorted((r for r in res["tracks"] if r["distance_m"] == r["distance_m"]), key=lambda r: -r["observed_s"])[:8]
    team = {0: "A (red)", 1: "B (blue)", None: "?"}
    out = [f"### {name}: {s['frames']} frames ({s['seconds']:.0f} s at {res['fps']:.0f} fps)",
           f"- M1 homography accepted on **{100 * s['m1_accepted']:.0f} %** of the calibrated frames "
           f"(every {res['calib_every']}.), after smoothing **{100 * s['with_homography']:.0f} %** of the frames have one",
           f"- players on the minimap: {s['players_per_frame']:.1f} per frame",
           f"- ball position known in {100 * s['ball_frames']:.0f} % of the frames "
           f"(flagged as in the air: {100 * s['flight_frames']:.0f} %)",
           (f"- off-pitch ball filter: {res['ball_dropped_off_pitch']} of {res['ball_detections']} ball detections "
            f"dropped (more than {res['off_pitch_margin_m']:g} m outside the lines)" if res.get("off_pitch_margin_m") is not None
            else "- off-pitch ball filter: off (every ball detection kept)"),
           f"- detector: `{weights}` · {s['s_per_frame']:.2f} s per processed frame",
           ]
    if s["with_homography"] < 0.2:
        out += ["", "⚠️ **Almost no homography.** M1 matches the lines of a standard 11-a-side pitch (105 × 68 m, "
                "FIFA markings) seen from a broadcast-like camera. Small-sided pitches (different size and "
                "markings), strong wide-angle / fisheye lenses (curved lines) and close-ups do not fit this "
                "model, so nothing reaches the minimap; detection, teams and the ball are still shown."]
    out += ["", "**Distance covered** (tracks seen for at least 5 s; only while in view, no re-identification):", "",
           "| track | team | seen (s) | distance (m) |", "|---|---|---|---|"]
    out += [f"| {r['track']} | {team.get(r['team'], '?')} | {r['observed_s']:.1f} | {r['distance_m']:.0f} |" for r in rows]
    if not rows:
        out.append("| - | - | - | no track seen for 5 s |")
    out += ["", "Positions are only right where the red pitch model lies on the real lines. "
            "Team colours are arbitrary (k-means clusters); grey on the heatmaps = never in view."]
    return "\n".join(out)


def run_video(video, sample, start, duration, fps, calib_every, finetuned, drop_off_pitch, progress=gr.Progress()):
    path = video or (str(SAMPLES / sample) if sample else None)
    if not path:
        raise gr.Error("Upload a video or pick a sample.")
    try:
        info = vp.probe(path)
    except Exception as e:
        raise gr.Error(f"Cannot read this video: {e}")
    start = float(start or 0)
    if info["duration"] and start >= info["duration"] - 0.5:
        raise gr.Error(f"The video is only {info['duration']:.1f} s long.")
    progress(0, desc="loading the detector")
    detector, weights = get_video_detector(bool(finetuned))
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(path).stem)[:40]
    out = VIDEO_OUT / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        res = vp.process_video(path, out, detector, vp.default_config(), RENDERER, vp.heatmap_style(), title=name,
                               progress=lambda f, s: progress(f, desc=s), fps=float(fps), start_s=start,
                               max_s=float(duration), calib_every=int(calib_every), weights_name=weights,
                               drop_off_pitch_ball=bool(drop_off_pitch))
    except ValueError as e:
        raise gr.Error(str(e))
    imwrite(out.with_suffix(".png"), res["final"])
    return str(out), rgb(res["final"]), [str(out), str(out.with_suffix(".png"))], video_markdown(res, name, weights)


def cached_clips(split="valid"):
    d = GSR_ROOT / split
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Soccer minimap demo", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Soccer minimap demo (M1, classical calibration)\n"
            "**Photo / single frame:** a broadcast frame or a photo of the printed pitch. M1 finds the pitch "
            "lines, estimates the image → pitch homography and projects the players onto a 105 × 68 m minimap. "
            "**Video:** the same per frame, plus smoothing, player tracking, teams, ball and heatmaps.")
        with gr.Tabs():
            with gr.Tab("Photo / single frame"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=320):
                        with gr.Tabs():
                            with gr.Tab("Your image"):
                                img_in = gr.Image(type="filepath", sources=["upload", "clipboard", "webcam"],
                                                  label="Image: drag and drop, paste (Ctrl+V) or webcam", height=260)
                                btn_img = gr.Button("Run", variant="primary")
                            with gr.Tab("SoccerNet-GSR frame"):
                                split = gr.Radio(["valid", "train"], value="valid", label="Split",
                                                 info="The test split is kept for the final numbers.")
                                clip = gr.Dropdown(cached_clips() or ["SNGS-045"], value="SNGS-045", allow_custom_value=True,
                                                   label="Clip", info="valid: SNGS-021 … 059, 078 … 096. Parameters were "
                                                   f"tuned on {', '.join(TUNING_CLIPS)}; other clips are unseen.")
                                frame_no = gr.Number(1, precision=0, minimum=1, maximum=750, label="Frame (1 - 750)")
                                btn_gsr = gr.Button("Fetch and run", variant="primary")
                                gr.Markdown("Fetched on demand (one frame ≈ 0.5 MB, cached in `data/`). "
                                            "Always broadcast mode; also shows the error in metres against the annotation.")
                        mode = gr.Radio([("Broadcast: TV / YouTube / SoccerNet frame", "broadcast"),
                                         ("Tabletop: phone photo of the printed pitch", "tabletop")],
                                        value="broadcast", label="Mode",
                                        info="Only changes which cameras the camera filter accepts.")
                        players = gr.Checkbox(True, label="Detect players and ball (YOLO, ~3 s on CPU; first run loads the model)")
                        with gr.Accordion("Advanced settings", open=False):
                            prior = gr.Checkbox(True, label="Camera filter (drop hypotheses whose implied camera is implausible)")
                            min_score = gr.Slider(0, 100, value=M1_DEFAULTS["matching"]["min_score"], step=1,
                                                  label="min_score (accept the homography above this score)")
                            hough = gr.Slider(10, 150, value=M1_DEFAULTS["lines"]["hough_threshold"], step=5,
                                              label="Hough threshold (votes; lower = more line segments)")
                            person_conf = gr.Slider(0.05, 0.95, value=DET_CFG["detector"]["conf"], step=0.05,
                                                    label="Person confidence threshold")
                            ball_conf = gr.Slider(0.01, 0.95, value=DET_CFG["detector"]["conf"], step=0.01,
                                                  label="Ball confidence threshold (COCO model finds few balls)")
                    with gr.Column(scale=2):
                        overlay = gr.Image(label="Pitch model drawn with M1's homography", format="jpeg", interactive=False)
                        with gr.Row():
                            minimap = gr.Image(label="Minimap", format="jpeg", interactive=False)
                            lines = gr.Image(label="Pitch mask (green) + Hough segments (red)", format="jpeg",
                                             interactive=False)
                        summary = gr.Markdown()
                        fig_file = gr.File(label="Full figure (also saved in results/debug/photo_demo/app/)")
            with gr.Tab("Video"):
                gr.Markdown(
                    "Upload a match video (a wide broadcast view works best; replays and close-ups get no homography). "
                    "Frames are resampled to the processing frame rate; M1 runs on every k-th of them and the "
                    "smoothing fills the rest. On a CPU about **1 s per processed frame** "
                    "(10 s at 10 fps = 100 frames ≈ 2 min).")
                with gr.Row():
                    with gr.Column(scale=1, min_width=320):
                        vid_in = gr.Video(sources=["upload"], label="Video file (mp4, mov, ...)", height=240)
                        vid_sample = gr.Dropdown(sample_videos(), value=None, label="... or a sample (data/demo_samples/videos)",
                                                 info="Used when no file is uploaded. 'unseen' clips were not used for tuning.")
                        with gr.Row():
                            vid_start = gr.Number(0, minimum=0, label="Start (s)")
                            vid_dur = gr.Slider(5, 60, value=10, step=5, label="Duration (s)")
                        vid_fps = gr.Radio([5, 10, 25], value=10, label="Processing frame rate (fps)",
                                           info="25 = every frame of a 25 fps video (best tracking, 2.5x slower than 10)")
                        vid_calib = gr.Slider(1, 10, value=3, step=1, label="M1 on every k-th processed frame")
                        vid_ft = gr.Checkbox(True, label="Fine-tuned detector (SoccerNet-GSR); off = COCO YOLO")
                        vid_off_pitch = gr.Checkbox(
                            False, label="Drop ball detections outside the pitch",
                            info=f"more than {BALL_CFG.get('off_pitch_margin_m') or 1:g} m outside the lines. Turn on "
                                 "when spare balls lie by the boards (they pull the ball track off the pitch); "
                                 "it also drops some high balls near the lines")
                        btn_vid = gr.Button("Process video", variant="primary")
                    with gr.Column(scale=2):
                        vid_out = gr.Video(label="Result: frame + live minimap + cumulative heatmaps", interactive=False)
                        vid_final = gr.Image(label="Final heatmaps of the clip", format="jpeg", interactive=False)
                        vid_files = gr.File(label="Download: result video (mp4) + final heatmaps (png); "
                                                  "also saved in data/demo_samples/tested/", file_count="multiple")
                        vid_summary = gr.Markdown()

        settings = [prior, min_score, hough, person_conf, ball_conf]
        outputs = [overlay, minimap, lines, summary, fig_file]
        btn_img.click(run_upload, [img_in, mode, players, *settings], outputs)
        btn_gsr.click(run_gsr, [split, clip, frame_no, players, *settings], outputs)
        btn_vid.click(run_video, [vid_in, vid_sample, vid_start, vid_dur, vid_fps, vid_calib, vid_ft, vid_off_pitch],
                      [vid_out, vid_final, vid_files, vid_summary])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", action="store_true", help="temporary public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = ap.parse_args()
    in_colab = "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ
    # in Colab (also when started with !python, where Gradio cannot detect Colab) the local
    # address is not reachable from the browser -> temporary public link
    build_app().launch(share=args.share or in_colab,
                       inbrowser=not (args.no_browser or in_colab),
                       server_port=args.port, allowed_paths=[str(OUT_DIR), str(VIDEO_OUT), str(SAMPLES)])


if __name__ == "__main__":
    main()

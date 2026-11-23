"""Browser app for the photo demo (Gradio): load an image, choose the settings, run M1.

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
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")    # no usage statistics to Gradio
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # works without `pip install -e .` (Colab)

import cv2
import gradio as gr

from soccer_minimap import photo_demo as pd
from soccer_minimap.config import REPO_ROOT, load_config
from soccer_minimap.io import imread, imwrite
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate

OUT_DIR = REPO_ROOT / "results" / "debug" / "photo_demo" / "app"
GSR_ROOT = REPO_ROOT / "data" / "soccernet_gsr"
TUNING_CLIPS = ("SNGS-022", "SNGS-040", "SNGS-087")       # parameters were tuned on these

TPL = PitchTemplate()
RENDERER = MinimapRenderer.from_config(TPL, load_config("pitch"))
DET_CFG = load_config("detection")
M1_DEFAULTS = load_config("calibration")["m1"]
_detector = None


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


def cached_clips(split="valid"):
    d = GSR_ROOT / split
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Soccer minimap - photo demo", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Soccer minimap - photo demo (M1, classical calibration)\n"
            "Load a broadcast frame or a photo of the printed pitch, choose the mode and press **Run**. "
            "M1 finds the pitch lines, estimates the image → pitch homography and projects the players "
            "onto a 105 × 68 m minimap.")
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

        settings = [prior, min_score, hough, person_conf, ball_conf]
        outputs = [overlay, minimap, lines, summary, fig_file]
        btn_img.click(run_upload, [img_in, mode, players, *settings], outputs)
        btn_gsr.click(run_gsr, [split, clip, frame_no, players, *settings], outputs)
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
                       server_port=args.port, allowed_paths=[str(OUT_DIR)])


if __name__ == "__main__":
    main()

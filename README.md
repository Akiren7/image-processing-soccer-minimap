# Vision-Based Soccer Analysis

**Player localization, tactical minimap generation and a live camera demonstration from a single soccer video.**
COM0418 Image Processing term project (2026–2027 Fall). Team: Barış Bağbekleyen · Mert Eser.

From one broadcast camera image, the system estimates the camera → pitch homography in every frame,
detects players, goalkeepers, referees and the ball, splits the players into two teams and projects
everyone onto a 2D tactical map in **metres** (105 × 68 m). Over a clip it produces team, player and ball
heatmaps and approximate distance covered. The research part measures how calibration choices change the
position error in metres: a classical line-based calibration (M1) against a learned keypoint model (M2), and
the effect of temporal smoothing of the homography (H2). The same pipeline runs on a printed tabletop pitch
filmed by a webcam, with pawns as players and a table-tennis ball.

## Pipeline

```
frame (broadcast video, photo or webcam)
 ├─ A: calibration
 │   pitch mask (HSV green + morphology + largest component)
 │   ├─ M1 (classical): top-hat → Canny → probabilistic Hough → line merging
 │   │     → line-family hypotheses (2+2 lines, vanishing-point geometry) and centre-circle hypotheses (RANSAC ellipse)
 │   │     → scoring against Hough segments → camera-plausibility filter → least-squares refinement
 │   └─ M2 (learned): YOLO-pose pitch keypoint model (39 points) → RANSAC homography
 │   → temporal smoothing (alpha-beta filter, hold of last valid H) → H_t : image px → pitch m
 └─ B: players and ball
     YOLO detection (player / goalkeeper / referee / ball; COCO or fine-tuned on SoccerNet-GSR)
     → ByteTrack (within a clip) → teams T1: shirt H-S histogram + k-means (k = 2)
     → ball: Kalman tracking, gap interpolation, ground / air split
 → foot point (box bottom centre) → H_t → minimap, heatmaps (coverage-normalised), distance
```

All positions are in metres on a 105 × 68 m pitch, origin at the top-left corner, x along the length,
y along the width (pointing down). Homographies map image pixels to pitch metres.

![Pitch template with keypoint ids](docs/figures/pitch_template.png)

## Setup

### Local (Python 3.12)

```bash
py -3.12 -m venv .venv
# install PyTorch first, CPU or CUDA wheel from https://pytorch.org
.venv/Scripts/python -m pip install torch torchvision
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest
```

PyTorch is deliberately not in `requirements.txt` so that the CUDA build shipped with Google Colab is not overwritten.

### Google Colab

Every notebook starts with these cells; they are repeated here for reference:

```python
!git clone https://github.com/Akiren7/image-processing-soccer-minimap.git
%cd image-processing-soccer-minimap
!pip install -q -r requirements.txt
```

`pip install -e .` alone is not enough: the notebooks and the web app need the extra packages listed in
`requirements.txt` (Ultralytics, remotezip, gdown, Gradio, …).

## Notebooks

Each notebook runs with `Runtime → Run all` in a fresh Colab runtime, downloads the data and weights it needs and
follows the structure *Environment setup · Dataset loading · Image-processing algorithms · Experimental procedures ·
Results and visualization · Conclusions*. Parameters are at the top of each notebook, and intermediate steps are
shown one by one. No Google Drive mount, token or GPU is needed: SoccerNet-GSR is read from Hugging Face, and our
weights and tabletop recordings come from public Drive links (`configs/weights.yaml`, downloaded with gdown). The
two training notebooks default to `TRAIN = False` (download our weights and validate them); `TRAIN = True` repeats
the training on a Colab GPU.

| Notebook | Content | |
|---|---|---|
| [01_calibration_M1](notebooks/01_calibration_M1.ipynb) | Classical calibration M1: HSV pitch mask, top-hat, Canny, Hough, line evaluation; homography hypotheses, centre circle, camera filter, metre error and ablations | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akiren7/image-processing-soccer-minimap/blob/main/notebooks/01_calibration_M1.ipynb) |
| [02b_train_keypoints](notebooks/02b_train_keypoints.ipynb) | Training the M2 pitch keypoint model (YOLO-pose) on labels generated from SoccerNet-GSR ground-truth homographies (`TRAIN = False` downloads weights) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akiren7/image-processing-soccer-minimap/blob/main/notebooks/02b_train_keypoints.ipynb) |
| [03_detection_teams_minimap](notebooks/03_detection_teams_minimap.ipynb) | Detection, tracking, team assignment, ball tracking, minimap, heatmaps and distance on a clip | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akiren7/image-processing-soccer-minimap/blob/main/notebooks/03_detection_teams_minimap.ipynb) |
| [03b_train_detector](notebooks/03b_train_detector.ipynb) | Fine-tuning YOLO on SoccerNet-GSR (player / goalkeeper / referee / ball) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akiren7/image-processing-soccer-minimap/blob/main/notebooks/03b_train_detector.ipynb) |
| [04_evaluation](notebooks/04_evaluation.ipynb) | Evaluation: all result tables in one place (M1, M1 vs M2 by view type, smoothing, detectors, teams, ball, distance, runtime) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akiren7/image-processing-soccer-minimap/blob/main/notebooks/04_evaluation.ipynb) |
| [05_tabletop_demo](notebooks/05_tabletop_demo.ipynb) | Tabletop demo on a recorded video, same code as the live mode: consensus calibration, camera from H, HSV + morphology, expected-size gate, ball Kalman filter; ablation on hand-labelled frames | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akiren7/image-processing-soccer-minimap/blob/main/notebooks/05_tabletop_demo.ipynb) |

## Demos

### Web app (Gradio)

```bash
.venv/Scripts/python app/photo_demo_app.py
```

On Windows, `run_photo_demo.bat` starts the same app. Tabs:

**Photo / single frame**

- **Your image** – drag and drop, paste or webcam; broadcast or tabletop mode, optional YOLO detection, and
  sliders for the camera filter, minimum score, Hough threshold and detection thresholds.
- **SoccerNet-GSR frame** – pick a clip and frame from the valid/train split; frames are fetched on demand.


**Video** – upload a video file; produces the annotated video with the minimap and end-of-clip heatmaps.

### Command line

```bash
# any video file -> annotated H.264 video with minimap and heatmaps
python scripts/process_video.py my_clip.mp4 --start 0 --duration 20 --fps 10 --calib-every 3

# calibration (+ detection) on photos, a folder or SoccerNet-GSR frames
python scripts/demo_photo.py photo.jpg --players
python scripts/demo_photo.py --gsr SNGS-045 --frames 1 251 501 --players

# SoccerNet-GSR clip end to end: stage 1 (M1 + detection per frame), stage 2 (smoothing, tracking, teams, ball, heatmaps)
python scripts/process_clip.py SNGS-087 --download
python scripts/analyze_clip.py SNGS-087 --video

# sample images and videos for the demo app (data/demo_samples/)
python scripts/make_demo_samples.py
```

`process_video.py` uses the fine-tuned detector by default (`--off-the-shelf` for COCO YOLO). Outputs are written
under `results/`; videos are not committed. If spare balls lie by the advertising boards, `--drop-off-pitch-ball`
(the "Drop ball detections outside the pitch" box in the web app) drops ball detections more than 1 m outside the
lines; it is off by default because it also drops high balls near the lines (`configs/tracking.yaml`).

### Live tabletop demo

A scaled pitch is printed (A2 at 1:200 or A4 at 1:400), filmed at roughly 45–60° by a webcam (a phone works as a
webcam), with red and blue pawns as players and an orange table-tennis ball. M1 calibrates once on the printed lines;
pawns and the ball are found by colour segmentation, projected through the same homography and accumulated into
time heatmaps (red team, blue team, ball) and distances (converted to real pitch metres). With a fixed number of pawns
per colour (`--pawns`, default 4) a pawn hidden by a hand keeps its id and last position, and a pawn carried elsewhere
takes over its id once it has been put down.

```bash
python scripts/make_printable_pitch.py            # PDFs in results/print/ (presets in configs/tabletop.yaml)
python scripts/tabletop_colors.py --camera 0      # tune the HSV ranges of the pawns and the ball
python scripts/tabletop_live.py --camera 0        # live minimap, heatmaps and distance
python scripts/tabletop_live.py --camera 0 --bw --scale 400   # black-and-white A4 print at 1:400
python scripts/tabletop_live.py --video table.mp4 --out table_minimap.mp4   # recorded video instead of the camera
```

Key `v` in the live demo records the raw camera frames and their exact times (`tabletop_rec_<time>.mp4` +
`tabletop_rec_<time>_times.csv` in `results/videos/`); the loop runs slower than the camera, so speeds need the real
frame times. `notebooks/05_tabletop_demo.ipynb` replays such a recording in Colab.
`scripts/tabletop_validate.py` checks a recording against a ruler without a stopwatch: it finds the periods in
which the ball lies still and the rolls between them, and compares them with measured points (`--points "x,y; ..."`,
paper mm) or a measured roll distance (`--roll-mm`). With the ball left at four marked points (two printed spots,
two measured with a ruler), the positions found through the homography were 1.0–4.6 mm from the marks on paper
(median 2.9 mm, i.e. 0.6 pitch metres).

On the demo recording of the A2 print (297 frames, every 10th labelled by hand,
`results/tables/tabletop_ball_labels_rec_1796149074.csv`), the ball is found in 96 % of the frames where it lies free
with precision 1.00 (92 % without taking the shaded ball, which turns red, back from the red mask by its shape);
without the expected-size gate precision falls to 0.83 (the hand is taken for the ball).
Segmentation, gates and tracking take about 45 ms per frame on a laptop CPU.

## Data

The main benchmark is [SoccerNet Game State Reconstruction](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025)
(public on Hugging Face, GPL-3.0): 30 s broadcast clips with player and ball boxes, team labels, ground-truth pitch
positions and annotated pitch lines. Only the needed files are read from the remote zips with HTTP range requests
(`src/soccer_minimap/datasets/soccernet_gsr.py`), so no full download is needed. GSR pitch coordinates (origin at the
centre spot) and line names are converted to the project convention; the conversion is checked by
`scripts/check_gsr_convention.py`. Parameters were tuned on the valid split only (development clips SNGS-022, 040, 087).

**Licence note:** SoccerNet frames, videos and any videos derived from them are **not redistributed** in this
repository (`data/`, `results/videos/` and `*.mp4` are ignored). Run the scripts to regenerate them locally.

## Weights

Trained weights are shared on Google Drive ("anyone with the link"). Their file ids are listed in
[`configs/weights.yaml`](configs/weights.yaml); a weights name such as `detector_gsr_best.pt` that is not in `weights/`
yet is downloaded with `gdown` on first use, so nothing has to be fetched by hand.

| Weights | Trained in | Note |
|---|---|---|
| `detector_gsr_best.pt` | `03b_train_detector` | YOLO26s, 1280 px, best epoch 15 of 25 (val mAP50-95 0.347) |
| `keypoints_gsr_best.pt` | `02b_train_keypoints` | YOLO26s-pose, 960 px, 39 pitch keypoints *(Drive link to be added)* |

![Detector training curves](results/figures/detector_gsr_training_curves.png)

## Results (SoccerNet-GSR **valid**, development clips)

All numbers below are on the **valid** split (clips SNGS-022, 040, 087), which was also used for tuning, so they are
optimistic. The ground-truth homographies of GSR are themselves noisy (about 0.5–1.6 m per clip), so differences
below roughly half a metre are not meaningful. CSV files are in [`results/tables/`](results/tables/).

### M1 classical calibration (90 frames, every 25th)

| Clip | Completeness | Success < 2 m | Median grid error (m) | Median player error (m) | ms / frame |
|---|---|---|---|---|---|
| SNGS-022 | 0.90 | 0.82 | 0.62 | 0.57 | 431 |
| SNGS-040 | 1.00 | 1.00 | 0.31 | 0.55 | 806 |
| SNGS-087 | 0.90 | 0.74 | 0.66 | 0.68 | 643 |
| **mean** | **0.93** | **0.85** | **0.53** | **0.60** | **627** |

Completeness is the share of frames with an accepted homography; failed frames are counted, not hidden. Ablation
(`m1_calibration_ablation_valid.csv`, success < 2 m): full M1 0.86 · without centre circle 0.51 · without camera
filter 0.75 (and 4.4× slower) · Hough threshold 80 instead of 40: 0.74.

### M1 vs M2 by view type (`m1_vs_m2_valid.csv`)

| Method | Completeness | Success < 2 m | Median grid error (m) |
|---|---|---|---|
| M1 | 0.93 | 0.86 | 0.51 |
| M2 (keypoints, first training round) | 0.66 | 0.44 | 0.75 |

M2 finds no homography in close-up frames and is 2–3 m off in wide frames; on valid, hypothesis H1 (M2 better than M1)
is not supported with the current model.

### H2 temporal smoothing (750 frames per clip, `h2_smoothing_valid.csv`)

| Calibrate every | Method | Completeness | Success < 2 m | Mean error (m) | Median error (m) |
|---|---|---|---|---|---|
| 1 frame | raw M1 | 0.94 | 0.82 | 1.94 | 0.53 |
| 1 frame | alpha-beta smoothing | **0.99** | **0.84** | **1.22** | 0.54 |
| 5 frames | hold last H | 0.98 | 0.80 | 2.63 | 0.80 |
| 5 frames | plain EMA | 0.97 | 0.60 | 2.09 | 1.59 |
| 5 frames | alpha-beta smoothing | 0.97 | 0.79 | 1.39 | 0.84 |

Smoothing raises completeness and lowers the mean error; the median is unchanged. With calibration on every 5th frame
the alpha-beta filter keeps most of the accuracy at a fifth of the M1 cost.

### Detection: off-the-shelf vs fine-tuned (every 5th frame, `detection_comparison_valid.csv`)

| Model | Person P | Person R | Person F1 | Ball P | Ball R | Foot error (m) |
|---|---|---|---|---|---|---|
| YOLO26s COCO | 0.94 | 0.91 | 0.92 | 0.45 | 0.29 | 0.33 |
| YOLO26s fine-tuned on GSR | 0.96 | 0.94 | **0.95** | **0.63** | 0.32 | 0.32 |

Person classes are merged; class-agnostic NMS removes duplicate player/referee boxes of the fine-tuned model.

### Teams, ball and distance (750 frames per clip, fine-tuned detector)

| | SNGS-022 | SNGS-040 | SNGS-087 |
|---|---|---|---|
| T1 team accuracy (detected boxes) | 0.997 | 0.930 | 0.986 |
| Ball track recall (20 px) | 0.58 | 0.49 | 0.76 |
| Ball track precision (20 px) | 0.92 | 0.86 | 0.96 |

Sources: `teams_t1_valid.csv`, `ball_tracking_valid.csv`. SNGS-040 has strong sun/shadow contrast.
Distance covered (`player_distance_valid.csv`, 84 tracks): median absolute error **4.6 %** against the GSR
ground-truth tracks, 65 % of tracks within 10 %.

## Results (SoccerNet-GSR **test**)

*To be filled: final numbers on the test split.*

## Repository layout

```
├── app/                    Gradio web app (photo, GSR frame and video tabs)
├── configs/                yaml parameters: pitch, calibration (M1/M2/smoothing), detection, teams, tracking, tabletop, training, weights
├── docs/figures/           figures used in this README
├── notebooks/              Colab notebooks (see above)
├── results/
│   ├── figures/            committed figures
│   └── tables/             result CSVs written by the scripts
├── scripts/                evaluation, demos, video processing, printable pitch, tabletop live mode
├── src/soccer_minimap/
│   ├── pitch/              105 × 68 m template, 39 keypoints, drawing, Roboflow keypoint mapping
│   ├── calibration/        pitch mask, Hough lines, line matching, centre circle, homography, M1, keypoint model (M2), smoothing
│   ├── detection/          YOLO wrapper and weights download
│   ├── tracking/           ByteTrack wrapper, ball tracking
│   ├── teams/              HSV histogram + k-means (T1)
│   ├── projection/         heatmaps
│   ├── datasets/           SoccerNet-GSR loader (remote zip), YOLO export
│   ├── eval/               line, calibration and detection metrics
│   ├── live/               printable pitch, tabletop mode
│   ├── photo_demo.py       shared code of the photo demo and the web app
│   └── video_pipeline.py   video → minimap pipeline
├── tests/                  pytest
├── requirements.txt
└── run_photo_demo.bat
```

## References and acknowledgements

- SoccerNet: Giancola et al., 2018; SoccerNet-v2, Deliège et al., CVPRW 2021; SoccerNet-Tracking, Cioppa et al., CVPRW 2022;
  SoccerNet Game State Reconstruction, Somers et al., CVPRW 2024.
- Calibration: Homayounfar et al., CVPR 2017; Chen & Little, CVPRW 2019; Jiang et al., WACV 2020;
  Theiner & Ewerth (TVCalib), WACV 2023; Magera et al., CVPRW 2024; Chu et al. (TS-WorldCup), CVPRW 2022.
- Classical methods: Duda & Hart, 1972 (Hough transform); Canny, 1986; Fischler & Bolles, 1981 (RANSAC);
  Zhang, 2000 (focal length from homographies); Hartley & Zisserman, *Multiple View Geometry*, 2004.
- Tools: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (detection, pose, ByteTrack implementation),
  OpenCV, scikit-learn, Gradio, Supervision.
- The Roboflow [`sports`](https://github.com/roboflow/sports) project was used as a reference (not copied) for the
  32-point pitch keypoint layout; see `src/soccer_minimap/pitch/roboflow.py`.
- SigLIP, Zhai et al., ICCV 2023; SoccerTrack, Scott et al., CVPRW 2022 (cited in the proposal for embedding-based
  teams and fixed-camera generalisation).

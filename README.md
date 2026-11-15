# Vision-Based Soccer Analysis

Player localization, tactical minimap generation and live camera demonstration
from a single broadcast soccer video. COM0418 Image Processing term project (2026–2027 Fall).

**Team:** Barış Bağbekleyen · Mert Eser

> Work in progress.

## Notebooks (Google Colab)

| Notebook | Content |
|---|---|
| [01_calibration_M1](notebooks/01_calibration_M1.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Akiren7/image-processing-soccer-minimap/blob/main/notebooks/01_calibration_M1.ipynb) | Classical calibration, part 1: HSV pitch segmentation, top-hat line enhancement, Canny, probabilistic Hough; evaluation against annotated pitch lines |

Each notebook runs with `Runtime → Run all` in a fresh Colab runtime and downloads the data it needs.

## Data

[SoccerNet Game State Reconstruction](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) (public, GPL-3.0):
broadcast clips with player boxes, team labels, ground-truth pitch positions and annotated pitch lines.
Only the needed files are read from the remote zips (`src/soccer_minimap/datasets/soccernet_gsr.py`), so no
full download is required. The GSR pitch coordinates (origin at the centre spot) and line names are mapped to the
project convention and verified with `scripts/check_gsr_convention.py`.

## Pitch model

All positions are expressed in metres on a 105 × 68 m pitch. Origin is the top-left corner,
x runs along the length and y along the width (pointing down). Homographies map
image pixels to pitch metres.

![Pitch template with keypoint ids](docs/figures/pitch_template.png)

## Local setup

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest
.venv/Scripts/python scripts/render_pitch.py
```

Install PyTorch separately (https://pytorch.org) before `pip install -r requirements.txt`.

## References

The Roboflow `sports` project (https://github.com/roboflow/sports) was used as a reference for
the 32-point pitch keypoint layout; see `src/soccer_minimap/pitch/roboflow.py`.

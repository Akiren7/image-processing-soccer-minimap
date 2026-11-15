# Vision-Based Soccer Analysis

Player localization, tactical minimap generation and live camera demonstration
from a single broadcast soccer video. COM0418 Image Processing term project (2026–2027 Fall).

**Team:** Barış Bağbekleyen · Mert Eser

> Work in progress. Colab notebooks, results tables and usage instructions will be added here.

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

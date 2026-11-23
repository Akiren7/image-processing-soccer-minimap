import numpy as np
import pytest

from soccer_minimap import photo_demo as pd
from soccer_minimap.config import load_config
from soccer_minimap.pitch import MinimapRenderer, PitchTemplate


def test_m1_config_modes_and_overrides():
    b, _ = pd.m1_config("broadcast")
    t, text = pd.m1_config("tabletop", camera_prior=False, min_score=60, hough_threshold=80)
    assert t["matching"]["camera_prior"]["enabled"] is False and "OFF" in text
    assert t["matching"]["min_score"] == 60 and t["lines"]["hough_threshold"] == 80
    assert b["matching"]["camera_prior"]["min_height_m"] != pd.m1_config("tabletop")[0]["matching"]["camera_prior"]["min_height_m"]
    with pytest.raises(ValueError):
        pd.m1_config("drone")


def test_figure_without_homography():
    """A plain green image has no lines: no homography, but every panel still renders."""
    img = np.zeros((360, 640, 3), np.uint8)
    img[:] = (40, 140, 40)
    tpl = PitchTemplate()
    cfg, text = pd.m1_config("broadcast")
    out = pd.analyze(img, cfg, tpl)
    assert out["res"]["H"] is None and out["dets"] is None
    fig = pd.make_figure("green.png", img, out, text, MinimapRenderer.from_config(tpl, load_config("pitch")), tpl)
    assert fig.ndim == 3 and fig.shape[1] == 2 * pd.PANEL_W


def test_app_builds():
    pytest.importorskip("gradio")
    import importlib.util
    from soccer_minimap.config import REPO_ROOT

    spec = importlib.util.spec_from_file_location("photo_demo_app", REPO_ROOT / "app" / "photo_demo_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.build_app() is not None

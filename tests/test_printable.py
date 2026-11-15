import numpy as np
import pytest

from soccer_minimap.config import load_config
from soccer_minimap.live.printable import make_pitch_figure, pitch_layout
from soccer_minimap.pitch import PitchTemplate

CFG = load_config("tabletop")["print"]
TPL = PitchTemplate()


@pytest.mark.parametrize("name", list(CFG["presets"]))
def test_page_has_exact_paper_size(name):
    import matplotlib.pyplot as plt

    preset = CFG["presets"][name]
    fig = make_pitch_figure(preset, TPL, CFG["colors"])
    np.testing.assert_allclose(fig.get_size_inches() * 25.4, preset["paper_mm"], atol=1e-6)
    plt.close(fig)


def test_a2_layout_is_1_to_200_and_centred():
    lay = pitch_layout(CFG["presets"]["A2"], TPL)
    assert lay["m2mm"] == pytest.approx(5.0)                       # 1 m = 5 mm  <=>  1 mm = 0.2 m
    np.testing.assert_allclose(lay["pitch_mm"], [525.0, 340.0])
    np.testing.assert_allclose(lay["origin"], [34.5, 40.0])


def test_pitch_too_large_for_paper_is_rejected():
    preset = {**CFG["presets"]["A4"], "scale": 200}                # 525 mm pitch on 297 mm paper
    with pytest.raises(ValueError):
        make_pitch_figure(preset, TPL, CFG["colors"])

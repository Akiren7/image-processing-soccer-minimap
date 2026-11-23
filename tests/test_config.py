from soccer_minimap.config import load_config, merge_config


def test_merge_config_merges_nested_and_keeps_base():
    base = {"a": 1, "m": {"x": 1, "y": {"z": 2}}}
    out = merge_config(base, {"m": {"y": {"z": 3}, "new": 4}, "b": 5})
    assert out == {"a": 1, "b": 5, "m": {"x": 1, "new": 4, "y": {"z": 3}}}
    assert base["m"]["y"]["z"] == 2                      # base is not modified


def test_tabletop_overrides_only_the_camera_prior():
    m1 = load_config("calibration")["m1"]
    t = merge_config(m1, load_config("tabletop")["m1"])
    assert t["lines"] == m1["lines"] and t["pitch_mask"] == m1["pitch_mask"]
    assert t["matching"]["camera_prior"]["min_height_m"] != m1["matching"]["camera_prior"]["min_height_m"]
    assert t["matching"]["min_score"] == m1["matching"]["min_score"]

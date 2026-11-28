import sys
import types

import pytest

from soccer_minimap import config
from soccer_minimap.detection import yolo_detector as yd


def test_registry_has_detector():
    assert config.load_config("weights")["drive"]["detector_gsr_best.pt"]


def test_bare_name_is_fetched_from_drive(tmp_path, monkeypatch):
    calls = []

    def fake_download(id, output, quiet):              # noqa: A002 (gdown's own argument name)
        calls.append(id)
        open(output, "wb").write(b"weights")

    monkeypatch.setattr(yd, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(config, "load_config", lambda name: {"drive": {"mine.pt": "FILE_ID"}})
    monkeypatch.setitem(sys.modules, "gdown", types.SimpleNamespace(download=fake_download))
    p = yd.resolve_weights("mine.pt")
    assert p == tmp_path / "mine.pt" and p.read_bytes() == b"weights" and calls == ["FILE_ID"]
    assert yd.resolve_weights("mine.pt") == p and calls == ["FILE_ID"]     # cached: no second download
    with pytest.raises(FileNotFoundError):
        yd.resolve_weights("some/dir/missing.pt")

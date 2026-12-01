from soccer_minimap.downloads import resolve_media


def test_resolve_media_prefers_a_local_file(tmp_path):
    f = tmp_path / "clip.mp4"
    f.write_bytes(b"x")
    assert resolve_media("clip.mp4", folder=tmp_path) == f


def test_resolve_media_without_drive_id_returns_none_or_raises(tmp_path):
    assert resolve_media("not_shared_anywhere.mp4", folder=tmp_path, required=False) is None
    try:
        resolve_media("not_shared_anywhere.mp4", folder=tmp_path)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("expected FileNotFoundError")

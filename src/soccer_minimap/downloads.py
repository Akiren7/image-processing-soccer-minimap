"""Demo media shared on Google Drive ("anyone with the link"), e.g. the recorded tabletop video
that notebook 05 processes in Colab. File ids: configs/weights.yaml -> media."""
from __future__ import annotations

from pathlib import Path

from .config import REPO_ROOT, load_config

MEDIA_DIR = REPO_ROOT / "data" / "demo_samples" / "tabletop"


def resolve_media(name: str, folder: Path | None = None, required: bool = True) -> Path | None:
    """Local file `folder/name` (default data/demo_samples/tabletop/), downloaded once with gdown
    from the Drive id in configs/weights.yaml -> media if it is not there yet. Returns None
    (or raises if `required`) when the file is neither local nor shared."""
    target = Path(folder or MEDIA_DIR) / name
    if target.exists():
        return target
    file_id = (load_config("weights").get("media") or {}).get(name)
    if not file_id:
        if required:
            raise FileNotFoundError(f"{name}: not in {target.parent} and no Drive id in configs/weights.yaml -> media")
        return None
    import gdown

    target.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=file_id, output=str(target), quiet=True)
    if not target.exists():
        raise FileNotFoundError(f"download of {name} from Drive failed (is the link public?)")
    return target

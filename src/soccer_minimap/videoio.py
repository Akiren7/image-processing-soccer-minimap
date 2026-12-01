"""Video output as H.264 MP4 (plays everywhere: browsers, phones, WhatsApp, PowerPoint).

OpenCV's VideoWriter with the "mp4v" FourCC writes MPEG-4 Part 2, which many players and
messaging apps reject; OpenCV builds usually have no H.264 encoder. Frames are therefore piped
to ffmpeg (the static binary shipped with the imageio-ffmpeg package) and encoded with libx264,
yuv420p, faststart. The file is written to an ASCII temporary path first and then moved
(ffmpeg and OpenCV both have trouble with non-ASCII paths on Windows).
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np


class H264Writer:
    def __init__(self, path, fps: float, size: tuple[int, int], crf: int = 23):
        import imageio_ffmpeg

        w, h = size
        if w % 2 or h % 2:
            raise ValueError("H.264 / yuv420p needs even frame sizes")
        self.path = Path(path)
        self.tmp = Path(tempfile.mkdtemp()) / "out.mp4"
        self.gen = imageio_ffmpeg.write_frames(
            str(self.tmp), (w, h), fps=fps, codec="libx264", pix_fmt_in="bgr24", macro_block_size=2,
            pix_fmt_out="yuv420p", output_params=["-crf", str(crf), "-preset", "medium", "-movflags", "+faststart"])
        self.gen.send(None)
        self.size = (w, h)

    def write(self, frame_bgr: np.ndarray) -> None:
        if frame_bgr.shape[1::-1] != self.size:
            raise ValueError(f"frame size {frame_bgr.shape[1::-1]} != {self.size}")
        self.gen.send(np.ascontiguousarray(frame_bgr))

    def close(self) -> Path:
        self.gen.close()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(self.tmp), str(self.path))
        return self.path


def retime(path, fps_written: float, fps_real: float) -> Path:
    """Fix the frame rate of a finished video in place without re-encoding (ffmpeg -itsscale,
    stream copy). Used when frames were written at a nominal rate (e.g. 30) but arrived slower
    (the live tabletop loop runs at 8-17 fps), so the video plays at the real speed."""
    import subprocess

    import imageio_ffmpeg

    path = Path(path)
    if fps_real <= 0 or abs(fps_written / fps_real - 1.0) < 0.01:
        return path
    tmp = Path(tempfile.mkdtemp())
    src, dst = tmp / ("in" + path.suffix), tmp / ("out" + path.suffix)
    shutil.copy(path, src)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-itsscale", f"{fps_written / fps_real:.6f}",
           "-i", str(src), "-c", "copy", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)
    shutil.move(str(dst), str(path))
    shutil.rmtree(tmp, ignore_errors=True)
    return path

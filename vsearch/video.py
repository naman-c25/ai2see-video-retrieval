"""Video discovery and timestamp-preserving frame sampling."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def list_videos(folder: str | Path) -> list[Path]:
    """Videos in `folder`, sorted by name. The file stem is the video ID."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Video folder not found: {folder}")
    videos = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        raise FileNotFoundError(f"No video files in {folder}")
    stems = [p.stem for p in videos]
    duplicates = sorted({s for s in stems if stems.count(s) > 1})
    if duplicates:
        raise ValueError(f"Video IDs must be unique, but these repeat: {duplicates}")
    return videos


def sample_frames(path: str | Path, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (time_s, BGR frame) about `fps` times per second of video.

    Frames are read in order instead of by seeking, because seeking in H.264 can
    land on a neighbouring frame. The time is the decoder's own presentation
    timestamp, so variable-frame-rate files are handled. Only the frames that are
    kept pay for colour conversion (`retrieve`).
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    try:
        native_fps = capture.get(cv2.CAP_PROP_FPS)
        if not 0 < native_fps < 1000:
            native_fps = 30.0
        step = 1.0 / fps
        slot = 0
        number = -1
        previous = -1.0
        while capture.grab():
            number += 1
            time_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if number and time_s <= previous:  # container has no usable timestamps
                time_s = number / native_fps
            previous = time_s
            if time_s + 0.5 / native_fps < slot * step:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            slot = int((time_s + 0.5 / native_fps) / step) + 1
            yield time_s, frame
    finally:
        capture.release()


def read_frame(path: str | Path, time_s: float) -> np.ndarray | None:
    """The frame at `time_s`, found by the same sequential read used for indexing."""
    capture = cv2.VideoCapture(str(path))
    try:
        native_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        while capture.grab():
            if capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 + 0.5 / native_fps >= time_s:
                ok, frame = capture.retrieve()
                return frame if ok else None
    finally:
        capture.release()
    return None

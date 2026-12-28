"""Build, save and load the on-disk index.

index/
  embeddings.npy  float16 [views, dim], unit length, grouped by frame
  index.json      frame table (video, time, number of views), model identity
                  and build statistics
The first view of each frame is the whole frame, the rest are its tiles.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .video import list_videos, sample_frames
from .views import crop_resized, frame_boxes

FORMAT_VERSION = 1


@dataclass
class Index:
    embeddings: np.ndarray  # [views, dim]
    video_ids: list[str]  # per frame
    times: np.ndarray  # per frame, seconds
    view_counts: np.ndarray  # per frame
    meta: dict

    def save(self, folder: str | Path) -> int:
        """Write the index and return its size in bytes."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "embeddings.npy", self.embeddings.astype(np.float16))
        frames = [
            [v, round(float(t), 3), int(n)] for v, t, n in zip(self.video_ids, self.times, self.view_counts)
        ]
        payload = {"format_version": FORMAT_VERSION, **self.meta, "frames": frames}
        (folder / "index.json").write_text(json.dumps(payload), encoding="utf-8")
        return sum((folder / name).stat().st_size for name in ("embeddings.npy", "index.json"))

    @classmethod
    def load(cls, folder: str | Path) -> "Index":
        folder = Path(folder)
        if not (folder / "index.json").is_file():
            raise FileNotFoundError(f"No index in {folder}. Run `python main.py index` first.")
        meta = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        if meta.pop("format_version") != FORMAT_VERSION:
            raise ValueError(f"{folder} was written by another version. Rebuild it.")
        frames = meta.pop("frames")
        embeddings = np.load(folder / "embeddings.npy").astype(np.float32)
        counts = np.array([f[2] for f in frames])
        if counts.sum() != len(embeddings):
            raise ValueError(f"{folder} is inconsistent. Rebuild it.")
        return cls(embeddings, [f[0] for f in frames], np.array([f[1] for f in frames]), counts, meta)


def build_index(videos: str | Path, encoder, fps: float, tile_rows: int, batch_size: int = 32) -> Index:
    """Decode every video once and embed each view of each sampled frame."""
    started = time.perf_counter()
    embedded: list[np.ndarray] = []
    pending: list[np.ndarray] = []
    video_ids: list[str] = []
    times: list[float] = []
    view_counts: list[int] = []
    encode_s = 0.0

    def flush(everything: bool = False) -> None:
        nonlocal encode_s
        while len(pending) >= batch_size or (everything and pending):
            t0 = time.perf_counter()
            embedded.append(encoder.encode_images(pending[:batch_size]))
            encode_s += time.perf_counter() - t0
            del pending[:batch_size]

    paths = list_videos(videos)
    for path in paths:
        before = len(times)
        for time_s, frame in sample_frames(path, fps):
            boxes = frame_boxes(frame.shape[1], frame.shape[0], tile_rows)
            pending.extend(crop_resized(frame, box, encoder.image_size) for box in boxes)
            view_counts.append(len(boxes))
            video_ids.append(path.stem)
            times.append(time_s)
            flush()
        if len(times) == before:
            raise ValueError(f"No frames could be decoded from {path}")
    flush(everything=True)

    meta = {
        "model_id": encoder.model_id,
        "revision": encoder.revision,
        "device": encoder.device,
        "image_size": encoder.image_size,
        "sample_fps": fps,
        "tile_rows": tile_rows,
        "videos": len(paths),
        "frames_processed": len(times),
        "images_encoded": sum(view_counts),
        "index_seconds": round(time.perf_counter() - started, 2),
        "encode_seconds": round(encode_s, 2),
    }
    return Index(np.concatenate(embedded), video_ids, np.array(times), np.array(view_counts), meta)

"""Build, save and load the on-disk index.

index/
  embeddings.npy  float16 [vectors, dim], unit length, one row per encoded crop
  view_rows.npy   int32, the embedding row of every view of every frame
  frames/N.jpg    frame N with its short side reduced to 720 px, for the verifier
  index.json      frame table, view layout, model identity and build statistics

A frame has one whole-frame view and one or more levels of tiles. The cameras are
often fixed, so a view that has not changed since it was last encoded points to
the same embedding row instead of being encoded again.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .video import list_videos, sample_frames
from .views import crop_resized, has_changed, thumbnail, view_levels

FORMAT_VERSION = 3
STORED_SHORT_SIDE = 720
FILES = ("embeddings.npy", "view_rows.npy", "index.json")


@dataclass
class Index:
    embeddings: np.ndarray  # [vectors, dim]
    view_rows: np.ndarray  # one entry per view, frame after frame, level after level
    video_ids: list[str]  # per frame
    times: np.ndarray  # per frame, seconds
    layout: dict[str, list[int]]  # video ID -> number of views at each level
    meta: dict
    jpegs: list[bytes] | None = None  # set while building
    folder: Path | None = None  # set when loaded

    def frame(self, number: int) -> np.ndarray:
        """The stored copy of a sampled frame, BGR."""
        data = self.jpegs[number] if self.jpegs else (self.folder / "frames" / f"{number}.jpg").read_bytes()
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def save(self, folder: str | Path) -> int:
        """Write the index and return its size in bytes."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "embeddings.npy", self.embeddings.astype(np.float16))
        np.save(folder / "view_rows.npy", self.view_rows.astype(np.int32))
        (folder / "frames").mkdir(exist_ok=True)
        for old in (folder / "frames").glob("*.jpg"):
            old.unlink()
        for number, data in enumerate(self.jpegs or []):
            (folder / "frames" / f"{number}.jpg").write_bytes(data)
        frames = [[v, round(float(t), 3)] for v, t in zip(self.video_ids, self.times)]
        payload = {"format_version": FORMAT_VERSION, **self.meta, "layout": self.layout, "frames": frames}
        (folder / "index.json").write_text(json.dumps(payload), encoding="utf-8")
        return sum((folder / name).stat().st_size for name in FILES) + sum(map(len, self.jpegs or []))

    @classmethod
    def load(cls, folder: str | Path) -> "Index":
        folder = Path(folder)
        if not (folder / "index.json").is_file():
            raise FileNotFoundError(f"No index in {folder}. Run `python main.py index` first.")
        meta = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        if meta.pop("format_version") != FORMAT_VERSION:
            raise ValueError(f"{folder} was written by another version. Rebuild it.")
        frames, layout = meta.pop("frames"), meta.pop("layout")
        embeddings = np.load(folder / "embeddings.npy").astype(np.float32)
        view_rows = np.load(folder / "view_rows.npy")
        if len(view_rows) != sum(sum(layout[f[0]]) for f in frames) or view_rows.max() >= len(embeddings):
            raise ValueError(f"{folder} is inconsistent. Rebuild it.")
        return cls(embeddings, view_rows, [f[0] for f in frames], np.array([f[1] for f in frames]), layout, meta, folder=folder)


def _compress(frame: np.ndarray) -> bytes:
    scale = min(1.0, STORED_SHORT_SIDE / min(frame.shape[:2]))
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def build_index(
    videos: str | Path, encoder, fps: float, tile_rows: list[int], reuse_threshold: float = 0.0, batch_size: int = 32
) -> Index:
    """Decode every video once and embed the views of each sampled frame.

    `reuse_threshold` is in grey levels (0-255). At 0 every view is encoded.
    """
    started = time.perf_counter()
    embedded: list[np.ndarray] = []
    pending: list[np.ndarray] = []
    view_rows: list[int] = []
    video_ids: list[str] = []
    times: list[float] = []
    layout: dict[str, list[int]] = {}
    frame_sizes: dict[str, list[int]] = {}
    jpegs: list[bytes] = []
    encoded = 0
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
        boxes: list = []
        last: list = []  # per view: (thumbnail when last encoded, its embedding row)
        for time_s, frame in sample_frames(path, fps):
            if not boxes:
                levels = view_levels(frame.shape[1], frame.shape[0], tile_rows)
                layout[path.stem] = [len(level) for level in levels]
                frame_sizes[path.stem] = [frame.shape[1], frame.shape[0]]
                boxes = [box for level in levels for box in level]
                last = [None] * len(boxes)
            for i, box in enumerate(boxes):
                crop = crop_resized(frame, box, encoder.image_size)
                small = thumbnail(crop) if reuse_threshold > 0 else None
                if small is None or last[i] is None or has_changed(small, last[i][0], reuse_threshold):
                    pending.append(crop)
                    last[i] = (small, encoded)
                    encoded += 1
                view_rows.append(last[i][1])
            jpegs.append(_compress(frame))
            video_ids.append(path.stem)
            times.append(time_s)
            flush()
        if not boxes:
            raise ValueError(f"No frames could be decoded from {path}")
    flush(everything=True)

    meta = {
        "model_id": encoder.model_id,
        "revision": encoder.revision,
        "device": encoder.device,
        "image_size": encoder.image_size,
        "sample_fps": fps,
        "tile_rows": tile_rows,
        "reuse_threshold": reuse_threshold,
        "frame_sizes": frame_sizes,
        "videos": len(paths),
        "frames_processed": len(times),
        "views": len(view_rows),
        "images_encoded": encoded,
        "index_seconds": round(time.perf_counter() - started, 2),
        "encode_seconds": round(encode_s, 2),
    }
    return Index(np.concatenate(embedded), np.array(view_rows), video_ids, np.array(times), layout, meta, jpegs)

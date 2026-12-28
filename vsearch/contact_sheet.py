"""One labelled tile per answer, for checking results by eye."""
from __future__ import annotations

import textwrap
from pathlib import Path

import cv2
import numpy as np

from .video import list_videos, read_frame

WIDTH, HEIGHT, CAPTION, COLUMNS = 800, 450, 96, 2


def _write(canvas: np.ndarray, text: str, y: int, scale: float, colour: tuple[int, int, int]) -> None:
    cv2.putText(canvas, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def make_contact_sheet(videos: str | Path, queries: list[dict], answers: list[dict], out: str | Path) -> None:
    paths = {p.stem: p for p in list_videos(videos)}
    texts = {q["id"]: q["text"] for q in queries}
    cells = []
    for a in answers:
        cell = np.full((HEIGHT + CAPTION, WIDTH, 3), 255, np.uint8)
        found = a["status"] == "FOUND"
        frame = read_frame(paths[a["video_id"]], a["time_s"]) if found else None
        if frame is not None:
            scale = min(WIDTH / frame.shape[1], HEIGHT / frame.shape[0])
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[:HEIGHT, :WIDTH]
            x = (WIDTH - small.shape[1]) // 2
            cell[: small.shape[0], x : x + small.shape[1]] = small
        result = f"{a['video_id']} @ {a['time_s']:.2f} s   score {a['score']:.3f}" if found else "NOT FOUND"
        if not found:
            cell[:HEIGHT] = 225
        _write(cell, f"{a['id']}   {result}", HEIGHT + 28, 0.75, (0, 0, 0))
        for i, line in enumerate(textwrap.wrap(texts[a["id"]], 82)[:2]):
            _write(cell, line, HEIGHT + 56 + 24 * i, 0.55, (90, 90, 90))
        cells.append(cell)
    if not cells:
        raise ValueError("No answers to draw")
    while len(cells) % COLUMNS:
        cells.append(np.full_like(cells[0], 255))
    sheet = np.vstack([np.hstack(cells[i : i + COLUMNS]) for i in range(0, len(cells), COLUMNS)])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    # imencode + write_bytes also works with non-ASCII paths on Windows
    ok, data = cv2.imencode(Path(out).suffix or ".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError(f"Cannot encode {out}")
    Path(out).write_bytes(data.tobytes())

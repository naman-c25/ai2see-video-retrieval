"""Crops ("views") of a frame that are embedded separately."""
from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x0, y0, x1, y1


def _starts(length: int, size: int, count: int) -> list[int]:
    if count == 1:
        return [(length - size) // 2]
    return [round(i * (length - size) / (count - 1)) for i in range(count)]


def tile_boxes(width: int, height: int, rows: int, overlap: float = 0.25) -> list[Box]:
    """Square, overlapping tiles covering the frame with `rows` rows.

    Neighbours overlap by at least `overlap` of a tile, so an object on one
    tile's edge sits further inside the next one. `rows=0` means no tiles.
    """
    if rows <= 0:
        return []
    # rows tiles with the given overlap span the short side exactly
    short = min(width, height)
    size = int(short / (rows - (rows - 1) * overlap))
    stride = size * (1 - overlap)

    def count(length: int) -> int:
        return 1 if length <= size else int(np.ceil((length - size) / stride - 1e-3)) + 1

    return [
        (x, y, x + size, y + size)
        for y in _starts(height, size, count(height))
        for x in _starts(width, size, count(width))
    ]


def frame_boxes(width: int, height: int, tile_rows: int) -> list[Box]:
    """The whole frame first, then its tiles."""
    return [(0, 0, width, height)] + tile_boxes(width, height, tile_rows)


def crop_resized(frame: np.ndarray, box: Box, size: int) -> np.ndarray:
    """Crop and resize to size x size RGB.

    The whole frame is squashed to a square. CLIP's stock preprocessing would
    centre-crop instead, which discards 44% of a 16:9 frame.
    """
    x0, y0, x1, y1 = box
    crop = frame[y0:y1, x0:x1]
    shrinking = crop.shape[0] > size or crop.shape[1] > size
    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

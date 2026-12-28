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
        # The tolerance stops a few pixels of rounding from adding a whole row
        return 1 if length <= size else int(np.ceil((length - size) / stride - 0.05)) + 1

    return [
        (x, y, x + size, y + size)
        for y in _starts(height, size, count(height))
        for x in _starts(width, size, count(width))
    ]


def view_levels(width: int, height: int, tile_rows: list[int]) -> list[list[Box]]:
    """The whole frame, then one list of tiles for each entry of `tile_rows`."""
    return [[(0, 0, width, height)]] + [tile_boxes(width, height, rows) for rows in tile_rows]


def context_box(box: Box, width: int, height: int, grow: float = 1.5) -> Box:
    """A square `grow` times the size of `box` around it, moved to stay inside the frame."""
    x0, y0, x1, y1 = box
    side = min(round((x1 - x0) * grow), width, height)
    x = min(max((x0 + x1 - side) // 2, 0), width - side)
    y = min(max((y0 + y1 - side) // 2, 0), height - side)
    return x, y, x + side, y + side


def thumbnail(crop: np.ndarray) -> np.ndarray:
    """Coarse grey version of a crop, used to notice change but not sensor noise."""
    grey = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return cv2.resize(grey, (28, 28), interpolation=cv2.INTER_AREA).astype(np.int16)


def has_changed(current: np.ndarray, reference: np.ndarray, threshold: float) -> bool:
    """True if any cell of the thumbnail moved by more than `threshold` grey levels.

    The maximum is used, not the mean, so a small moving object is not averaged away.
    """
    return bool(np.abs(current - reference).max() > threshold)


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

"""Rank frames of an index for text queries."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .encoder import clean_query, split_order
from .index import Index
from .views import Box, context_box, view_levels


def load_queries(path: str | Path) -> list[dict]:
    queries = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(queries, list):
        raise ValueError("Queries must be a JSON array")
    for q in queries:
        if not isinstance(q, dict) or "id" not in q or not isinstance(q.get("text"), str):
            raise ValueError(f'Each query needs "id" and "text": {q!r}')
    return queries


def level_scores(index: Index, query: np.ndarray) -> np.ndarray:
    """[frames, levels]: the best cosine similarity within each level of views."""
    similarity = (index.embeddings @ query)[index.view_rows]
    counts = np.array([index.layout[v] for v in index.video_ids])
    starts = np.concatenate([[0], np.cumsum(counts.ravel())[:-1]])
    return np.maximum.reduceat(similarity, starts).reshape(counts.shape)


def score_frames(index: Index, query: np.ndarray, tile_weight: float) -> np.ndarray:
    """One score per frame: a blend of whole-frame and best-view cosine similarity."""
    levels = level_scores(index, query)
    return (1 - tile_weight) * levels[:, 0] + tile_weight * levels.max(axis=1)


def order_scores(index: Index, main: np.ndarray, reference: np.ndarray, relation: str) -> np.ndarray:
    """Score frames for "main event after/before reference event".

    Adds how much better the reference event fits some earlier (for "after") or
    later (for "before") frame of the same video than it fits this frame. So the
    reference must be visible on the right side of the answer, and no longer, or
    not yet, visible in the answer itself. Frames with nothing on that side are out.
    """
    result = np.full(len(main), -np.inf)
    videos = np.array(index.video_ids)
    for video in dict.fromkeys(index.video_ids):
        rows = np.flatnonzero(videos == video)
        rows = rows[np.argsort(index.times[rows], kind="stable")]
        if relation == "before":
            rows = rows[::-1]
        best_so_far = np.maximum.accumulate(reference[rows])
        result[rows[1:]] = main[rows[1:]] + best_so_far[:-1] - reference[rows[1:]]
    return result


@dataclass
class Candidate:
    frame: int
    score: float
    box: Box  # of the best tile, in pixels of the original frame


def find_candidates(index: Index, query: np.ndarray, scores: np.ndarray, count: int, min_gap_s: float = 2.0) -> list[Candidate]:
    """The best `count` frames, at least `min_gap_s` apart so they are not near-copies."""
    similarity = (index.embeddings @ query)[index.view_rows]
    sizes = np.array([sum(index.layout[v]) for v in index.video_ids])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    chosen: list[int] = []
    for i in np.argsort(-scores, kind="stable"):
        if all(index.video_ids[i] != index.video_ids[j] or abs(index.times[i] - index.times[j]) >= min_gap_s for j in chosen):
            chosen.append(int(i))
        if len(chosen) == count:
            break
    result = []
    for i in chosen:
        width, height = index.meta["frame_sizes"][index.video_ids[i]]
        boxes = [b for level in view_levels(width, height, index.meta["tile_rows"]) for b in level]
        tiles = similarity[starts[i] + 1 : starts[i] + sizes[i]]
        best = 1 + int(np.argmax(tiles)) if len(tiles) else 0
        result.append(Candidate(i, float(scores[i]), boxes[best]))
    return result


def context_crop(index: Index, candidate: Candidate) -> np.ndarray:
    """The best tile with some surroundings, cut from the stored frame."""
    stored = index.frame(candidate.frame)
    width, height = index.meta["frame_sizes"][index.video_ids[candidate.frame]]
    scale = stored.shape[0] / height
    x0, y0, x1, y1 = (round(v * scale) for v in context_box(candidate.box, width, height))
    return stored[y0:y1, x0:x1]


def search_one(
    index: Index, encoder, verifier, query: dict, tile_weight: float, candidates: int, threshold: float,
    preview_size: int = 0,
) -> dict:
    """Answer one query. A clause such as "after the bus leaves" changes the ranking.

    The verifier looks at every candidate at `preview_size` and then checks only the
    most convincing one at full size; with `preview_size` 0 it checks them all at full
    size. The best is returned if its log-odds exceed `threshold`, otherwise NOT_FOUND. Without a verifier the
    best-scoring frame is always returned.
    """
    text, relation, reference = split_order(clean_query(query["text"]))
    vectors = encoder.encode_texts([text] + ([reference] if relation else []))
    scores = score_frames(index, vectors[0], tile_weight)
    if relation:
        scores = order_scores(index, scores, score_frames(index, vectors[1], tile_weight), relation)
    if verifier is None:
        best, score = int(np.argmax(scores)), float(np.max(scores))
    else:
        found = find_candidates(index, vectors[0], scores, candidates)
        crops = [context_crop(index, c) for c in found]
        if preview_size and len(crops) > 1:
            pick = int(np.argmax(verifier.check(text, crops, preview_size)))
            found, crops = [found[pick]], [crops[pick]]
        checks = verifier.check(text, crops)
        best, log_odds = found[int(np.argmax(checks))].frame, max(checks)
        if log_odds <= threshold:
            return {"id": query["id"], "status": "NOT_FOUND"}
        score = 1 / (1 + float(np.exp(-log_odds)))
    return {
        "id": query["id"],
        "status": "FOUND",
        "video_id": index.video_ids[best],
        "time_s": round(float(index.times[best]), 3),
        "score": round(score, 4),
    }

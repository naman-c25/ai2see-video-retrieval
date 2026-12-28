"""Rank frames of an index for text queries."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .encoder import clean_query, main_event
from .index import Index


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


def search(index: Index, encoder, queries: list[dict], tile_weight: float) -> list[dict]:
    """The single best frame for each query, in input order."""
    answers = []
    for q in queries:
        vector = encoder.encode_texts([main_event(clean_query(q["text"]))])[0]
        scores = score_frames(index, vector, tile_weight)
        best = int(np.argmax(scores))
        answers.append(
            {
                "id": q["id"],
                "status": "FOUND",
                "video_id": index.video_ids[best],
                "time_s": round(float(index.times[best]), 3),
                "score": round(float(scores[best]), 4),
            }
        )
    return answers

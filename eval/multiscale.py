"""Checkpoint 2 comparison: models, tile levels and score blends on the labelled queries.

    python eval/multiscale.py build --videos videos --model laion/CLIP-ViT-B-32-laion2B-s34B-b79K --fps 2
    python eval/multiscale.py report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from vsearch.encoder import Encoder, clean_query, main_event  # noqa: E402
from vsearch.index import Index, build_index  # noqa: E402
from vsearch.search import level_scores  # noqa: E402

CACHE = HERE / "cache"
QUERIES = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))["queries"]
GIVEN = sum(q["id"][0] == "Q" for q in QUERIES)

# Each blend maps [frames, levels] to one score. Level 0 is the whole frame,
# level 1 the large tiles (2 rows), level 2 the small tiles (3 rows).
BLENDS = {
    "whole frame": lambda s: s[:, 0],
    "whole + large (checkpoint 1)": lambda s: 0.5 * s[:, 0] + 0.5 * s[:, :2].max(1),
    "whole + small": lambda s: 0.5 * s[:, 0] + 0.5 * s[:, [0, 2]].max(1),
    "whole + best of all": lambda s: 0.5 * s[:, 0] + 0.5 * s.max(1),
    "mean of three levels": lambda s: s.mean(1),
    "0.5 whole, 0.25 each": lambda s: s @ np.array([0.5, 0.25, 0.25], np.float32),
    "large + small, no whole": lambda s: s[:, 1:].mean(1),
}


def average_precision(scores: np.ndarray, relevant: np.ndarray) -> float:
    hits = relevant[np.argsort(-scores)]
    return float((np.cumsum(hits) / np.arange(1, len(hits) + 1))[hits].mean())


def evaluate(index: Index, vectors: np.ndarray, blend, stride: int = 1) -> tuple[list[str], float]:
    """Missed queries, and mean average precision over sampled frames."""
    ids, times = np.array(index.video_ids)[::stride], index.times[::stride]
    misses, precisions = [], []
    for q, vector in zip(QUERIES, vectors):
        scores = blend(level_scores(index, vector))[::stride]
        inside = np.any([(times >= a) & (times <= b) for a, b in q["intervals"]], axis=0)
        relevant = inside & (ids == q["video_id"])
        precisions.append(average_precision(scores, relevant))
        best = int(np.argmax(scores))
        if not relevant[best]:
            misses.append(f"{q['id']}@{ids[best]}:{times[best]:g}")
    return misses, float(np.mean(precisions))


def report() -> None:
    print(f"| model | fps | score | given /{GIVEN} | dev /{len(QUERIES) - GIVEN} | mAP | misses |")
    print("|---|---|---|---|---|---|---|")
    for folder in sorted(p for p in CACHE.iterdir() if p.is_dir()):
        index = Index.load(folder)
        encoder = Encoder(index.meta["model_id"], index.meta["revision"])
        vectors = encoder.encode_texts([main_event(clean_query(q["text"])) for q in QUERIES])
        fps = index.meta["sample_fps"]
        for stride in (1, 2) if fps == 2 else (1,):
            for name, blend in BLENDS.items():
                misses, m = evaluate(index, vectors, blend, stride)
                bad = sum(x[0] == "Q" for x in misses)
                print(f"| {folder.name} | {fps / stride:g} | {name} | {GIVEN - bad} | {len(QUERIES) - GIVEN - (len(misses) - bad)} | {m:.3f} | {' '.join(misses)} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("build")
    p.add_argument("--videos", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--fps", type=float, default=1)
    p.add_argument("--reuse-threshold", type=float, default=12)
    p.add_argument("--name")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.command == "report":
        report()
    else:
        built = build_index(args.videos, Encoder(args.model), args.fps, [2, 3], args.reuse_threshold)
        built.save(CACHE / (args.name or args.model.split("/")[-1]))
        print(json.dumps(built.meta))

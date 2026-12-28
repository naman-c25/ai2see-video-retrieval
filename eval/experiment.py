"""Checkpoint 1 experiment. Compare models, crops and sampling rates on the hand-labelled development queries.

    python eval/experiment.py embed --videos videos --model openai/clip-vit-base-patch32
    python eval/experiment.py report

`embed` caches 2 fps embeddings (whole frame, stock centre crop, 2-row tiles), so
`report` can compare scoring and sampling choices without running the images again.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from vsearch.encoder import Encoder, clean_query, main_event  # noqa: E402
from vsearch.video import list_videos, sample_frames  # noqa: E402
from vsearch.views import crop_resized, tile_boxes  # noqa: E402

CACHE = HERE / "cache"
QUERIES = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))["queries"]


def embed(videos: str, model: str) -> None:
    encoder = Encoder(model)
    images, ids, times = [], [], []
    for path in list_videos(videos):
        for t, frame in sample_frames(path, 2):
            h, w = frame.shape[:2]
            centre = ((w - h) // 2, 0, (w - h) // 2 + h, h)
            boxes = [centre, (0, 0, w, h)] + tile_boxes(w, h, 2)
            images += [crop_resized(frame, b, encoder.image_size) for b in boxes]
            ids.append(path.stem)
            times.append(t)
    encoder.encode_images(images[:32])  # warm up
    t0 = time.perf_counter()
    vectors = np.concatenate([encoder.encode_images(images[i : i + 32]) for i in range(0, len(images), 32)])
    rate = len(images) / (time.perf_counter() - t0)
    CACHE.mkdir(exist_ok=True)
    np.savez(
        CACHE / (model.split("/")[-1] + ".npz"),
        images=vectors.reshape(len(ids), -1, vectors.shape[-1]),
        model=model, ids=ids, times=times, rate=rate,
    )
    print(f"{model}: {len(images)} images, {rate:.1f} images/s")


def average_precision(scores: np.ndarray, relevant: np.ndarray) -> float:
    """1.0 when every frame showing the evidence outranks every other frame."""
    hits = relevant[np.argsort(-scores)]
    return float((np.cumsum(hits) / np.arange(1, len(hits) + 1))[hits].mean())


def report() -> None:
    crops = {
        "centre crop": lambda s: s[:, 0],
        "whole frame": lambda s: s[:, 1],
        "best tile": lambda s: s[:, 2:].max(1),
        "blend 0.5": lambda s: 0.5 * s[:, 1] + 0.5 * s[:, 1:].max(1),
    }
    raw = [q["text"] for q in QUERIES]
    clean = [clean_query(t) for t in raw]
    texts = {"raw": raw, "clean": clean, "clean+main": [main_event(t) for t in clean]}
    print("| model | img/s | text | fps | scoring | given /5 | dev /8 | mAP | misses |")
    print("|---|---|---|---|---|---|---|---|---|")
    for file in sorted(CACHE.glob("*.npz")):
        c = np.load(file)
        encoder = Encoder(str(c["model"]))
        for text, wording in texts.items():
            similarity = np.einsum("fvd,qd->qfv", c["images"], encoder.encode_texts(wording))
            for stride, fps in ((1, 2), (2, 1), (4, 0.5)):
                ids, times = c["ids"][::stride], c["times"][::stride]
                for name, score in crops.items():
                    misses, precisions = [], []
                    for q, s in zip(QUERIES, similarity):
                        scores = score(s[::stride])
                        inside = np.any([(times >= a) & (times <= b) for a, b in q["intervals"]], axis=0)
                        relevant = inside & (ids == q["video_id"])
                        precisions.append(average_precision(scores, relevant))
                        best = int(np.argmax(scores))
                        if not relevant[best]:
                            misses.append(f"{q['id']}@{ids[best]}:{times[best]:g}")
                    given = 5 - sum(m[0] == "Q" for m in misses)
                    dev = len(QUERIES) - 5 - sum(m[0] == "D" for m in misses)
                    print(f"| {file.stem} | {float(c['rate']):.0f} | {text} | {fps} | {name} | {given} | {dev} | {np.mean(precisions):.3f} | {' '.join(misses)} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("embed")
    p.add_argument("--videos", required=True)
    p.add_argument("--model", required=True)
    sub.add_parser("report")
    args = parser.parse_args()
    embed(args.videos, args.model) if args.command == "embed" else report()

"""Top frames before and after a change, side by side, with the rank of the evidence.

    python eval/compare.py --videos videos --before index_baseline --after index --out results/checkpoint2

A green border means the frame lies inside the hand-labelled interval, red means
it does not. "Evidence rank" is the position of the best-ranked labelled frame.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from vsearch.encoder import Encoder, clean_query, main_event  # noqa: E402
from vsearch.index import Index  # noqa: E402
from vsearch.search import score_frames  # noqa: E402
from vsearch.video import list_videos, read_frame  # noqa: E402

TOP, WIDTH, HEIGHT = 3, 320, 180


def load_index(folder: str) -> Index:
    """Also reads the checkpoint 1 format, so the frozen baseline index can be used."""
    meta = json.loads((Path(folder) / "index.json").read_text(encoding="utf-8"))
    if meta["format_version"] != 1:
        return Index.load(folder)
    embeddings = np.load(Path(folder) / "embeddings.npy").astype(np.float32)
    frames = meta.pop("frames")
    layout = {v: [1, n - 1] for v, _, n in frames}
    return Index(embeddings, np.arange(len(embeddings)), [f[0] for f in frames], np.array([f[1] for f in frames]), layout, meta)


def rank(index: Index, queries: list[dict]) -> list[dict]:
    encoder = Encoder(index.meta["model_id"], index.meta["revision"])
    ids, rows = np.array(index.video_ids), []
    for q in queries:  # one at a time, as main.py does
        vector = encoder.encode_texts([main_event(clean_query(q["text"]))])[0]
        scores = score_frames(index, vector, 0.5)
        order = np.argsort(-scores)
        inside = np.any([(index.times >= a) & (index.times <= b) for a, b in q["intervals"]], axis=0) & (ids == q["video_id"])
        rows.append({
            "top": [(str(ids[i]), float(index.times[i]), float(scores[i]), bool(inside[i])) for i in order[:TOP]],
            "evidence_rank": int(np.flatnonzero(inside[order])[0]) + 1,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--videos", "--before", "--after", "--out"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    queries = [q for q in json.loads((HERE / "labels.json").read_text(encoding="utf-8"))["queries"] if q["id"][0] == "Q"]
    before, after = rank(load_index(args.before), queries), rank(load_index(args.after), queries)
    paths = {p.stem: p for p in list_videos(args.videos)}

    def cell(item) -> np.ndarray:
        video, time_s, score, good = item
        image = cv2.resize(read_frame(paths[video], time_s), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        cv2.rectangle(image, (0, 0), (WIDTH - 1, HEIGHT - 1), (60, 160, 60) if good else (50, 50, 220), 6)
        caption = np.full((26, WIDTH, 3), 255, np.uint8)
        cv2.putText(caption, f"{video} @ {time_s:.0f} s   {score:.3f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return np.vstack([image, caption])

    gap = np.full((HEIGHT + 26, 24, 3), 255, np.uint8)
    total = WIDTH * TOP * 2 + 24

    def banner(text: str) -> np.ndarray:
        strip = np.full((30, total, 3), 235, np.uint8)
        cv2.putText(strip, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        return strip

    rows = [banner(f"LEFT: before, top {TOP}.   RIGHT: after, top {TOP}.   Green border: labelled evidence. Red: not.")]
    lines = ["| Query | Before | Evidence rank | After | Evidence rank |", "|---|---|---|---|---|"]
    for q, b, a in zip(queries, before, after):
        rows += [banner(f"{q['id']}  {q['text']}"), np.hstack([*map(cell, b["top"]), gap, *map(cell, a["top"])])]
        answers = [f"{r['top'][0][0]} @ {r['top'][0][1]:.0f} s, {'correct' if r['top'][0][3] else '**wrong**'}" for r in (b, a)]
        lines.append(f"| {q['id']} | {answers[0]} | {b['evidence_rank']} | {answers[1]} | {a['evidence_rank']} |")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.jpg").write_bytes(cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Can the retrieval score alone reject absent queries? Calibration queries only.

    python eval/score_rejection.py --index index

AUC is the chance that a random present query outscores a random absent one:
0.5 is guessing, 1.0 is perfect. "Best threshold" is fitted on these queries,
so it is an optimistic upper bound.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from vsearch.encoder import Encoder, clean_query, main_event  # noqa: E402
from vsearch.index import Index  # noqa: E402
from vsearch.search import level_scores, score_frames  # noqa: E402


def auc(present: np.ndarray, absent: np.ndarray) -> float:
    return float(np.mean((present[:, None] > absent) + 0.5 * (present[:, None] == absent)))


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--index", required=True)
index = Index.load(parser.parse_args().index)
encoder = Encoder(index.meta["model_id"], index.meta["revision"])

present = [q["text"] for q in json.loads((HERE / "labels.json").read_text(encoding="utf-8"))["queries"] if q["id"][0] == "D"]
absent = [q["text"] for q in json.loads((HERE / "rejection_labels.json").read_text(encoding="utf-8"))["queries"] if q["set"] == "calibration"]


def features(text: str) -> list[float]:
    vector = encoder.encode_texts([main_event(clean_query(text))])[0]
    scores, levels = score_frames(index, vector, 0.5), level_scores(index, vector)
    ids = np.array(index.video_ids)
    per_video = sorted((scores[ids == v].max() for v in set(ids)), reverse=True)
    return [scores.max(), levels[:, 0].max(), levels.max(), (scores.max() - scores.mean()) / scores.std(), scores.max() - np.median(scores), per_video[0] - per_video[1]]


NAMES = ["blended score", "best whole frame", "best view", "z-score of best frame", "best minus median", "best video minus second"]
p, n = np.array([features(t) for t in present]), np.array([features(t) for t in absent])
print("| Signal | AUC | Best threshold: correct of 30 |\n|---|---|---|")
for i, name in enumerate(NAMES):
    cuts = np.concatenate([p[:, i], n[:, i]])
    best = max(int((p[:, i] >= c).sum() + (n[:, i] < c).sum()) for c in cuts)
    print(f"| {name} | {auc(p[:, i], n[:, i]):.2f} | {best} |")

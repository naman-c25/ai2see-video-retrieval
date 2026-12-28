"""Test the checkpoint 2 prediction: what do smaller tiles do to Q11, per model?

    python eval/probe_q11.py        (needs the caches made by eval/multiscale.py build)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.multiscale import BLENDS, CACHE, QUERIES  # noqa: E402
from vsearch.encoder import Encoder, clean_query  # noqa: E402
from vsearch.index import Index  # noqa: E402
from vsearch.search import level_scores  # noqa: E402

q = next(q for q in QUERIES if q["id"] == "Q11")
(start, end), video = q["intervals"][0], q["video_id"]
print("| Model | Tiles | Best evidence frame | Best other frame | Margin | Answer |")
print("|---|---|---|---|---|---|")
for name in ("CLIP-ViT-B-32-laion2B-s34B-b79K", "siglip2-base-patch32-256", "siglip2-base-patch16-224"):
    index = Index.load(CACHE / name)
    vector = Encoder(index.meta["model_id"]).encode_texts([clean_query(q["text"])])[0]
    whole_seconds = np.isclose(index.times % 1, 0, atol=0.05) | np.isclose(index.times % 1, 1, atol=0.05)
    levels, ids, times = level_scores(index, vector)[whole_seconds], np.array(index.video_ids)[whole_seconds], index.times[whole_seconds]
    evidence = (ids == video) & (times >= start) & (times <= end)
    for tiles in ("whole + large (checkpoint 1)", "whole + small", "whole + best of all"):
        s = BLENDS[tiles](levels)
        best = int(np.argmax(s))
        print(f"| {name} | {tiles} | {s[evidence].max():.3f} | {s[~evidence].max():.3f} | {s[evidence].max() - s[~evidence].max():+.3f} | {ids[best]} @ {times[best]:.0f} s |")

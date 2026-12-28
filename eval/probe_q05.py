"""Test the explanation for the weak Q05 result by changing only the wording.

    python eval/probe_q05.py --index index
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vsearch.encoder import Encoder  # noqa: E402
from vsearch.index import Index  # noqa: E402
from vsearch.search import score_frames  # noqa: E402

BASE = "a pedestrian walking left across the foreground"
WORDINGS = [
    BASE + " after the bus and bicycle are gone",
    BASE + " after the bus is gone",
    BASE + " after the bicycle is gone",
    BASE,
    BASE.replace("left", "right"),
]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--index", required=True)
index = Index.load(parser.parse_args().index)
encoder = Encoder(index.meta["model_id"], index.meta["revision"])
for wording, vector in zip(WORDINGS, encoder.encode_texts(WORDINGS)):
    scores = score_frames(index, vector, 0.5)
    top = np.argsort(-scores)[:5]
    print(wording)
    print("   " + "  ".join(f"{index.video_ids[i]}@{index.times[i]:.0f}s {scores[i]:.3f}" for i in top))

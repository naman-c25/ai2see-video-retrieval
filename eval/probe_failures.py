"""Why do Q22 and Q23 fail? Verifier log-odds for chosen frames and wordings.

    python eval/probe_failures.py --index index
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import main  # noqa: E402
from vsearch.encoder import Encoder  # noqa: E402
from vsearch.index import Index  # noqa: E402
from vsearch.search import context_crop, find_candidates  # noqa: E402
from vsearch.verifier import Verifier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--index", required=True)
index = Index.load(parser.parse_args().index)
encoder = Encoder(index.meta["model_id"], index.meta["revision"])
verifier = Verifier(main.DEFAULT_VERIFIER, main.DEFAULT_VERIFIER_REVISION)

PROBES = [
    ("V2", [16, 17, 18, 19, 20, 21], ["the bus crossing in front of the orange lift"]),
    ("V4", [30, 37, 50, 56], [
        "the customer upright again with the bag on their shoulder at the snack table",
        "the customer upright with the bag on their shoulder at the snack table",
        "a person standing at a snack table with a black bag on their shoulder",
    ]),
]
for video, times, wordings in PROBES:
    print(f"\n| {video} | " + " | ".join(f"{t} s" for t in times) + " |\n|" + "---|" * (len(times) + 1))
    for text in wordings:
        vector = encoder.encode_texts([text])[0]
        row = []
        for t in times:
            only = np.array([0.0 if v == video and s == t else -np.inf for v, s in zip(index.video_ids, index.times)])
            row.append(verifier.check(text, [context_crop(index, find_candidates(index, vector, only, 1)[0])])[0])
        print(f"| {text} | " + " | ".join(f"{x:.1f}" for x in row) + " |")

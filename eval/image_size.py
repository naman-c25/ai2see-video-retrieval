"""Verifier log-odds at smaller image sizes, on all labelled queries.

    python eval/image_size.py --index index --out results/checkpoint4/image_size.json

Keeps, for each candidate, whether its frame shows the evidence, so rules can be
compared afterwards without running the model again.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import main  # noqa: E402
from vsearch import verifier as verifier_module  # noqa: E402
from vsearch.encoder import Encoder, clean_query, main_event  # noqa: E402
from vsearch.index import Index  # noqa: E402
from vsearch.search import context_crop, find_candidates, score_frames  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--index", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--sizes", type=int, nargs="+", default=[384, 320])
args = parser.parse_args()

index = Index.load(args.index)
encoder = Encoder(index.meta["model_id"], index.meta["revision"])
verifier = verifier_module.Verifier(main.DEFAULT_VERIFIER, main.DEFAULT_VERIFIER_REVISION)
labels = [q for name in ("labels.json", "rejection_labels.json") for q in json.loads((HERE / name).read_text(encoding="utf-8"))["queries"]]
result = {}
for label in labels:
    text = main_event(clean_query(label["text"]))
    row = {"present": label["video_id"] is not None, "shows_evidence": [], "log_odds": {s: [] for s in args.sizes}, "seconds": {s: 0.0 for s in args.sizes}}
    vector = encoder.encode_texts([text])[0]
    for c in find_candidates(index, vector, score_frames(index, vector, main.DEFAULT_TILE_WEIGHT), 3):
        time_s = index.times[c.frame]
        row["shows_evidence"].append(index.video_ids[c.frame] == label["video_id"] and any(a <= time_s <= b for a, b in label["intervals"]))
        crop = context_crop(index, c)
        for size in args.sizes:
            verifier_module.INPUT_SIZE = size
            begin = time.perf_counter()
            row["log_odds"][size].append(round(verifier.check(text, crop), 2))
            row["seconds"][size] += time.perf_counter() - begin
    row["seconds"] = {s: round(v, 2) for s, v in row["seconds"].items()}
    result[label["id"]] = row
    print(label["id"], row["log_odds"], flush=True)
Path(args.out).write_text("{\n" + ",\n".join(f' "{k}": {json.dumps(v)}' for k, v in result.items()) + "\n}\n", encoding="utf-8")
print("DONE")

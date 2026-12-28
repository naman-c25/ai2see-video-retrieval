"""Time repeated search the way the brief asks, and save the answers.

    python eval/benchmark.py --index index --queries queries.json --out results/checkpoint4/baseline

Start-up covers imports, loading both models and the index, and one warm-up
query. Then every query is timed on its own, in several passes, from raw text to
answer, including text encoding, frame decoding and verification.
"""
import time

started = time.perf_counter()

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import main  # noqa: E402
from vsearch.encoder import Encoder  # noqa: E402
from vsearch.index import Index  # noqa: E402
from vsearch.search import load_queries, search_one  # noqa: E402
from vsearch.verifier import Verifier  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--index", required=True)
parser.add_argument("--queries", required=True)
parser.add_argument("--out", required=True, help="prefix for _answers.json and _timing.json")
parser.add_argument("--preview-size", type=int, default=main.DEFAULT_PREVIEW_SIZE)
parser.add_argument("--passes", type=int, default=3)
args = parser.parse_args()

index = Index.load(args.index)
encoder = Encoder(index.meta["model_id"], index.meta["revision"], "cpu")
verifier = Verifier(main.DEFAULT_VERIFIER, main.DEFAULT_VERIFIER_REVISION, "cpu")
queries = load_queries(args.queries)


def run(query: dict) -> dict:
    return search_one(index, encoder, verifier, query, main.DEFAULT_TILE_WEIGHT, main.DEFAULT_CANDIDATES, main.DEFAULT_THRESHOLD, args.preview_size)


run({"id": "warm-up", "text": "a person near a door"})
start_up = time.perf_counter() - started

seconds, passes = [], []
for number in range(args.passes):
    answers = []
    for query in queries:
        begin = time.perf_counter()
        answers.append(run(query))
        seconds.append(time.perf_counter() - begin)
    passes.append(answers)
    print(f"pass {number + 1}: {sum(seconds[-len(queries):]):.1f} s", flush=True)

report = {
    "device": "cpu",
    "preview_size": args.preview_size,
    "processor": platform.processor(),
    "torch_threads": torch.get_num_threads(),
    "indexed_frames": len(index.video_ids),
    "index_seconds": index.meta["index_seconds"],
    "index_bytes_on_disk": sum(p.stat().st_size for p in Path(args.index).rglob("*") if p.is_file()),
    "start_up_seconds": round(start_up, 2),
    "queries": len(queries),
    "passes": args.passes,
    "warm_median_ms": round(1000 * float(np.median(seconds)), 1),
    "warm_p95_ms": round(1000 * float(np.percentile(seconds, 95)), 1),
    "same_answers_in_every_pass": all(p == passes[0] for p in passes),
    "per_query_ms": {q["id"]: [round(1000 * s) for s in seconds[i :: len(queries)]] for i, q in enumerate(queries)},
}
Path(args.out + "_timing.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
Path(args.out + "_answers.json").write_text(json.dumps(passes[0], indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "per_query_ms"}, indent=1))

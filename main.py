"""Index a folder of videos once, then find the best frame for each text query.

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python main.py sheet  --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_MODEL = "google/siglip2-base-patch32-256"
DEFAULT_REVISION = "94dffa8cb1179de3e03f091dbc3917e5d5a9ae84"
DEFAULT_FPS = 1.0
DEFAULT_TILE_ROWS = [3]
DEFAULT_REUSE_THRESHOLD = 12.0
DEFAULT_TILE_WEIGHT = 0.5
DEFAULT_VERIFIER = "Qwen/Qwen3.5-0.8B"
DEFAULT_VERIFIER_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
DEFAULT_CANDIDATES = 3
DEFAULT_THRESHOLD = -3.0
DEFAULT_PREVIEW_SIZE = 256


def write_json(path: str, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_index(args) -> None:
    from vsearch.encoder import Encoder
    from vsearch.index import build_index

    t0 = time.perf_counter()
    revision = args.revision or (DEFAULT_REVISION if args.model == DEFAULT_MODEL else None)
    encoder = Encoder(args.model, revision, args.device)
    load_s = time.perf_counter() - t0
    index = build_index(args.videos, encoder, args.fps, args.tile_rows, args.reuse_threshold)
    size = index.save(args.out)
    print(json.dumps({**index.meta, "model_load_seconds": round(load_s, 2), "index_bytes": size}, indent=2))


def run_search(args) -> None:
    from vsearch.encoder import Encoder
    from vsearch.index import Index
    from vsearch.search import load_queries, search_one
    from vsearch.verifier import Verifier

    t0 = time.perf_counter()
    queries = load_queries(args.queries)
    index = Index.load(args.index)
    encoder = Encoder(index.meta["model_id"], index.meta["revision"], args.device)
    encoder.encode_texts(["warm up"])
    verifier = None
    if args.candidates > 0:
        revision = DEFAULT_VERIFIER_REVISION if args.verifier == DEFAULT_VERIFIER else None
        verifier = Verifier(args.verifier, revision, args.device)
        for size in (args.preview_size or 448, 448):
            verifier.check("warm up", [index.frame(0)[:448, :448]], size)
    ready_s = time.perf_counter() - t0

    answers, latencies = [], []
    for query in queries:
        t0 = time.perf_counter()
        answers.append(
            search_one(index, encoder, verifier, query, args.tile_weight, args.candidates, args.threshold, args.preview_size)
        )
        latencies.append((time.perf_counter() - t0) * 1000)
    write_json(args.out, answers)

    for a in answers:
        found = a["status"] == "FOUND"
        print(f"{a['id']}: " + (f"{a['video_id']} @ {a['time_s']:.3f} s  score {a['score']:.4f}" if found else "NOT_FOUND"))
    if latencies:
        latencies.sort()
        print(f"start-up {ready_s:.2f} s, warm query median {latencies[len(latencies) // 2]:.0f} ms, max {latencies[-1]:.0f} ms")


def run_sheet(args) -> None:
    from vsearch.contact_sheet import make_contact_sheet
    from vsearch.search import load_queries

    answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))
    make_contact_sheet(args.videos, load_queries(args.queries), answers, args.out)
    print(f"wrote {args.out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("index", help="embed every video once and save the index")
    p.add_argument("--videos", required=True, help="folder of videos; file names are the video IDs")
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=DEFAULT_FPS, help="frames sampled per second (default %(default)s)")
    p.add_argument("--tile-rows", type=int, nargs="*", default=DEFAULT_TILE_ROWS, help="rows of tiles per frame; several values give several tile sizes, no value gives none (default %(default)s)")
    p.add_argument("--reuse-threshold", type=float, default=DEFAULT_REUSE_THRESHOLD, help="grey-level change (0-255) that makes a view worth encoding again; 0 encodes every view (default %(default)s)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face CLIP or SigLIP model (default %(default)s)")
    p.add_argument("--revision", help="model commit (default: pinned for the default model)")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    p.set_defaults(run=run_index)

    p = commands.add_parser("search", help="answer queries from a saved index")
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tile-weight", type=float, default=DEFAULT_TILE_WEIGHT, help="0 = whole frame only, 1 = best view only")
    p.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES, help="frames shown to the verifier; 0 turns rejection off (default %(default)s)")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="log-odds of yes a match must exceed (default %(default)s)")
    p.add_argument("--preview-size", type=int, default=DEFAULT_PREVIEW_SIZE, help="image size for the first look at all candidates; 0 checks each one at full size (default %(default)s)")
    p.add_argument("--verifier", default=DEFAULT_VERIFIER, help="Hugging Face vision-language model (default %(default)s)")
    p.add_argument("--device", default="auto")
    p.set_defaults(run=run_search)

    p = commands.add_parser("sheet", help="draw the answered frames for review")
    p.add_argument("--videos", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(run=run_sheet)

    args = parser.parse_args()
    try:
        args.run(args)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

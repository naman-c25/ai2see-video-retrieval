"""Baseline (always answers) against verified search on one set of labelled queries.

    python eval/rejection.py --index index --set calibration --out results/checkpoint3/calibration.json

Only "calibration" may be used to choose the rule. "heldout" and "supplied" are
for measuring it afterwards. The JSON keeps every candidate's log-odds.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import main  # noqa: E402
from vsearch.encoder import Encoder  # noqa: E402
from vsearch.index import Index  # noqa: E402
from vsearch.search import search_one  # noqa: E402
from vsearch.verifier import Verifier  # noqa: E402


def load(name: str) -> list[dict]:
    older = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))["queries"]
    newer = json.loads((HERE / "rejection_labels.json").read_text(encoding="utf-8"))["queries"]
    if name.startswith("order-"):
        order = json.loads((HERE / "order_labels.json").read_text(encoding="utf-8"))["queries"]
        return [q for q in order if q["set"] == name.removeprefix("order-")]
    prefix = {"calibration": "D", "supplied": "Q"}.get(name)
    return [q for q in older if q["id"][0] == prefix] + [q for q in newer if q["set"] == name]


def is_correct(label: dict, answer: dict) -> bool:
    if label["video_id"] is None or answer["status"] == "NOT_FOUND":
        return label["video_id"] is None and answer["status"] == "NOT_FOUND"
    return answer["video_id"] == label["video_id"] and any(a <= answer["time_s"] <= b for a, b in label["intervals"])


def show(answer: dict) -> str:
    return "NOT_FOUND" if answer["status"] == "NOT_FOUND" else f"{answer['video_id']} @ {answer['time_s']:.0f} s"


class Recorder:
    def __init__(self, verifier):
        self.verifier, self.values = verifier, []

    def check(self, text, crops, *size):
        values = self.verifier.check(text, crops, *size)
        self.values += [round(v, 2) for v in values]
        return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", required=True)
    parser.add_argument("--set", required=True, choices=["calibration", "heldout", "supplied", "final", "order-supplied", "order-development", "order-test"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    index = Index.load(args.index)
    encoder = Encoder(index.meta["model_id"], index.meta["revision"])
    recorder = Recorder(Verifier(main.DEFAULT_VERIFIER, main.DEFAULT_VERIFIER_REVISION))
    rows = []
    print("| Query | Present | Baseline | | Improved | | Log-odds of the candidates |\n|---|---|---|---|---|---|---|")
    for label in load(args.set):
        query = {"id": label["id"], "text": label["text"]}
        recorder.values = []
        base = search_one(index, encoder, None, query, main.DEFAULT_TILE_WEIGHT, 0, 0)
        started = time.perf_counter()
        new = search_one(index, encoder, recorder, query, main.DEFAULT_TILE_WEIGHT, main.DEFAULT_CANDIDATES, main.DEFAULT_THRESHOLD, main.DEFAULT_PREVIEW_SIZE)
        seconds = time.perf_counter() - started
        row = {
            **query, "present": label["video_id"] is not None, "baseline": base, "improved": new,
            "baseline_correct": is_correct(label, base), "improved_correct": is_correct(label, new),
            "log_odds": recorder.values, "seconds": round(seconds, 2),
        }
        rows.append(row)
        mark = {True: "yes", False: "no"}
        print(f"| {row['id']} | {mark[row['present']]} | {show(base)} | {mark[row['baseline_correct']]} | {show(new)} | {mark[row['improved_correct']]} | {row['log_odds']} |", flush=True)

    present, absent = [r for r in rows if r["present"]], [r for r in rows if not r["present"]]
    summary = {
        "present": len(present),
        "absent": len(absent),
        "baseline_present_correct": sum(r["baseline_correct"] for r in present),
        "improved_present_correct": sum(r["improved_correct"] for r in present),
        "false_matches_rejected": sum(r["improved_correct"] for r in absent),
        "correct_matches_lost": [r["id"] for r in present if r["baseline_correct"] and not r["improved_correct"]],
        "matches_gained": [r["id"] for r in present if r["improved_correct"] and not r["baseline_correct"]],
        "present_but_not_found": [r["id"] for r in present if r["improved"]["status"] == "NOT_FOUND"],
        "present_wrong_moment": [r["id"] for r in present if r["improved"]["status"] == "FOUND" and not r["improved_correct"]],
        "false_matches_left": [r["id"] for r in absent if not r["improved_correct"]],
        "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2],
    }
    print(json.dumps(summary, indent=2))
    Path(args.out).write_text(json.dumps({"summary": summary, "queries": rows}, indent=1) + "\n", encoding="utf-8")

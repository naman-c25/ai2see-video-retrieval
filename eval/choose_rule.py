"""Compare rejection rules on the 70 development queries, from saved log-odds.

    python eval/choose_rule.py

Reads results/checkpoint3/rule1 (crop) and whole_frame_log_odds.json (the same
candidates, asked about the whole frame), so it runs without any model.
"""
import json
from pathlib import Path

SAVED = Path(__file__).resolve().parent.parent / "results" / "checkpoint3"
whole = json.loads((SAVED / "whole_frame_log_odds.json").read_text())
queries = [q for s in ("calibration", "supplied", "heldout") for q in json.loads((SAVED / "rule1" / f"{s}.json").read_text(encoding="utf-8"))["queries"]]

EVIDENCE = {
    "crop": lambda crop, full: crop,
    "whole frame": lambda crop, full: full,
    "higher of the two": lambda crop, full: [max(p) for p in zip(crop, full)],
    "mean of the two": lambda crop, full: [sum(p) / 2 for p in zip(crop, full)],
}

present = sum(q["present"] for q in queries)
print(f"Baseline: {sum(q['baseline_correct'] for q in queries)} of {present} present queries correct, 0 of {len(queries) - present} absent rejected.\n")
print(f"| Evidence | Candidates | Cut-off | Correct of {present} | Wrong frame | False matches of {len(queries) - present} |\n|---|---|---|---|---|---|")
for name, combine in EVIDENCE.items():
    for count in (3, 5):
        for cut in (0, -1.5, -3):
            correct = wrong = 0
            false = []
            for q in queries:
                values = combine(q["log_odds"], whole[q["id"]]["log_odds"])[:count]
                if max(values) <= cut:
                    continue
                if not q["present"]:
                    false.append(q["id"])
                elif whole[q["id"]]["shows_evidence"][values.index(max(values))]:
                    correct += 1
                else:
                    wrong += 1
            print(f"| {name} | {count} | {cut} | {correct} | {wrong} | {len(false)} {' '.join(false)} |")

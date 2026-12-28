"""Compare verifier image sizes on all 98 labelled queries, from saved log-odds.

    python eval/choose_size.py

448 px is the checkpoint 3 setting and comes from its saved results.
"""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent.parent / "results"
small = json.loads((RESULTS / "checkpoint4" / "image_size.json").read_text())
full = {}
for name in ("rule1/calibration", "rule1/heldout", "supplied", "final"):
    for q in json.loads((RESULTS / "checkpoint3" / f"{name}.json").read_text(encoding="utf-8"))["queries"]:
        full[q["id"]] = q["log_odds"][:3]

present = [q for q in small if small[q]["present"]]
absent = [q for q in small if not small[q]["present"]]
print(f"| Image side | Cut-off | Correct of {len(present)} | Wrong frame | False matches of {len(absent)} | Highest absent |\n|---|---|---|---|---|---|")
for size in ("448", "384", "320"):
    values = {q: full[q] if size == "448" else small[q]["log_odds"][size] for q in small}
    for cut in (-1, -1.5, -2, -2.5):
        accepted = [q for q in present if max(values[q]) > cut]
        correct = [q for q in accepted if small[q]["shows_evidence"][values[q].index(max(values[q]))]]
        false = [q for q in absent if max(values[q]) > cut]
        print(f"| {size} | {cut} | {len(correct)} | {len(accepted) - len(correct)} | {len(false)} {' '.join(false)} | {max(max(values[q]) for q in absent)} |")
print("\nCorrect at -1.5 with 448 but not with the smaller size, and the reverse:\n")
def correct(size):
    values = {q: full[q] if size == "448" else small[q]["log_odds"][size] for q in present}
    return {q for q in present if max(values[q]) > -1.5 and small[q]["shows_evidence"][values[q].index(max(values[q]))]}
for size in ("384", "320"):
    print(f"- {size}: lost {sorted(correct('448') - correct(size))}, gained {sorted(correct(size) - correct('448'))}")

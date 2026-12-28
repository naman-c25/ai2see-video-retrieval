# Notes, checkpoint 1

These describe commit `b91f5d8`. Check it out to reproduce them.

## Measurements

| | |
|---|---|
| Model and weights | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`, revision `1a25a446712ba5ee05982a381eed697ef9b435cf` |
| Device | CPU, AMD Ryzen 7 5800HS, 16 GB RAM, float32 |
| Frames processed | 120 (2 videos of 60 s at 1 fps), 1,080 views embedded |
| Index size | 1,108,392 bytes (1.1 MB) |
| Indexing time | 46.2 s, of which 39.1 s is the model; plus 3.3 s to load it |
| Warm query latency | median 19 to 27 ms, max 29 ms (5 queries, three runs) |
| Search start-up | about 3.3 s to load the index and model |

A warm query includes cleaning, text encoding and ranking, one query at a time, after one warm-up query.

## Sampling: 1 frame per second

The shortest event I labelled lasts 2.5 s, so 1 fps gives it at least two frames. I compared rates on 13 labelled queries with the final model and scoring:

| Rate | Correct (of 13) | mAP |
|---|---|---|
| 0.5 fps | 10 | 0.781 |
| **1 fps** | 11 | 0.775 |
| 2 fps | 11 | 0.759 |

2 fps doubles the indexing cost and finds nothing more here; 0.5 fps misses one more event. The limit of this choice is that an action shorter than about a second can fall between samples; `--fps` raises the rate.

## Choosing the model and crops

The 13 queries are the 5 supplied plus 8 I wrote, with time intervals labelled by eye (`eval/labels.json`). At 1 fps with the final query cleaning and scoring:

| Model | Correct (of 13) | mAP | Views/s on CPU |
|---|---|---|---|
| OpenAI CLIP ViT-B/32 | 9 | 0.661 | 25 |
| **LAION CLIP ViT-B/32** | 11 | 0.775 | 29 |
| OpenAI CLIP ViT-B/16 | 11 | 0.762 | 6 |
| SigLIP2 B/16 | 11 | 0.791 | 7 |

SigLIP2 ranks slightly better, but takes about four times as long for the same number of correct answers. OpenAI B/16 reached 12 of 13 with the uncleaned queries, at about a fifth of the speed.

For the LAION model, what each frame is reduced to:

| Views | Correct (of 13) | mAP |
|---|---|---|
| Centre crop (CLIP's stock preprocessing) | 10 | 0.649 |
| Whole frame, squashed to a square | 11 | 0.724 |
| Best tile only | 11 | 0.720 |
| **Half whole frame, half best view** | 11 | 0.775 |

The stock centre crop throws away 44% of a 16:9 frame. The whole frame carries the scene and the tiles carry small objects. Tiles cost nine times the encoding of the whole frame alone, for better ranking but no extra correct answers on this set.

These are small differences on 13 queries over 2 videos, and I chose settings on the same queries, so expect lower numbers on new footage. The full table is in [experiments.md](experiments.md).

## Weak result: Q05 found the bus instead of the pedestrian

"Show a pedestrian walking left across the foreground **after the bus and bicycle are gone**" first returned V2 @ 17 s: the bus in full view, and no pedestrian.

**Explanation.** CLIP matches the things a sentence names. It does not process "after" or "gone", so naming the bus pulls the result towards the bus.

**Test.** If that is right, the answer should follow whichever object is named. I changed only the wording (`python eval/probe_q05.py --index index`):

| Wording | Top frame | What it shows |
|---|---|---|
| ... after the bus and bicycle are gone | V2 @ 17 s | bus |
| ... after the bus is gone | V2 @ 17 s | bus |
| ... after the bicycle is gone | V2 @ 35 s | bicycle |
| (no clause) | V2 @ 51 s | pedestrian, correct |
| walking **right**, no clause | V2 @ 51 s | same frame, though they walk left |

The prediction held. It depends on the model, though: across the settings I compared, LAION B/32 and OpenAI B/32 always missed Q05 with the clause left in, while OpenAI B/16 and SigLIP2 got it right in some settings. Search therefore drops "after/before/once/until ..." clauses and ranks on the event that was asked for.

**What this does not fix.** The order is never checked. Q05 is right because the pedestrian is only in view after the bus and bicycle have left. If a pedestrian had also crossed earlier, the search could return that moment. The last row shows direction is ignored too.

## Other known weaknesses

- "Someone standing in front of the glass double doors" (D06) fails with every model at the final settings. The person is a dark silhouette against bright glass, about a quarter of the frame high, so size alone does not explain it.
- "Pink striped leggings" (D04) lands in the right video at the wrong time.
- A query with no match still gets an answer.

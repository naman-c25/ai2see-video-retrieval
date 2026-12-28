# Report, checkpoint 4: event order and faster repeated search

Earlier notes: [checkpoint 1](results/checkpoint1/NOTES.md), [checkpoint 2](results/checkpoint2/NOTES.md), [checkpoint 3](results/checkpoint3/NOTES.md).

**Result.** 16 of the 24 public queries are correct, against 14 for the frozen checkpoint 3 system. Q21 and Q24 are gained and none is lost. The median warm query takes 4.3 s instead of 6.0 s (28% less). "Correct" means the frame lies inside the interval I labelled by eye, or `NOT_FOUND` when nothing matches.

## Measurements

Same laptop (AMD 8-core CPU, no GPU, 8 threads), same index, same 24 queries, 448-pixel verification in all three.

| | Checkpoint 3 | Final, two-step check off | **Final** |
|---|---|---|---|
| Warm median per query | 6.00 s | 5.75 s | **4.35 s** |
| Warm p95 per query | 6.12 s | 6.28 s | **4.51 s** |
| New process to first answer | 21.5 s | | 21.2 s |
| Public queries correct | 14 of 24 | | 16 of 24 |

| Index (unchanged) | |
|---|---|
| Indexed frames | 240 (4 videos, 1 per second) |
| Build time | 97.7 s, of which 83.0 s is feature extraction |
| Size on disk | 47.1 MB, almost all of it stored frames |

- **Warm:** one warm-up query, then three passes of all 24, each query timed alone (`eval/benchmark.py`). Timing runs from raw text to answer: text encoding, ranking, frame decoding and verification. Answers were identical in every pass.
- **Cold:** median of three new processes per version, ending when a one-query run finishes. It includes imports, loading both models and one warm-up check. Model files were probably in the operating system's file cache, so a first run after a reboot is slower.
- **Caching:** no answers or features are cached between queries. Only the models and the index embeddings stay in memory.

## The bottleneck and the one improvement

Verification takes nearly all of a query. Profiling one check showed about 65% in the language model and 35% in the vision part, mostly plain matrix multiplication. The levers were therefore fewer image tokens or fewer checks.

**Two-step check.** All 3 candidates are first shown at 256 pixels, in one batch. Only the most convincing one is checked at 448 pixels, and that check alone decides `FOUND` or `NOT_FOUND`.

I compared options on the 98 labelled queries from checkpoints 2 and 3 (55 present, 43 absent), at the old cut-off:

| Option | Correct of 55 | False matches of 43 |
|---|---|---|
| All candidates at 448 (checkpoint 3) | 38 | 0 |
| All at 384 | 37 | 2 |
| All at 320 | 37 | 2 |
| **256 first, then the best at 448** | **38** | **0** |

The last row is computed from saved scores of both sizes ([size_choice.md](results/checkpoint4/size_choice.md) has the others).

**Trade-off.** If the small image ranks a wrong candidate first, the right one is never checked in detail. That cost no correct answer here, but the chosen frame often changes, and a query can be accepted with a lower score (Q02 went from 0.99 to 0.62).

## Event order

"X after Y" was handled by ignoring Y. Now both events are scored. A frame gains when Y fits some *earlier* frame of the same video better than it fits this one. For "before", it is a later frame. So Y must have happened on the right side, and must no longer, or not yet, be visible.

I also lowered the cut-off from -1.5 to -3, because correct frames of new development queries scored between the two, while the highest of 43 absent queries scored -3.9.

Both choices were frozen in commit `0d47dd7`, then measured once on new queries:

| Unseen test | Checkpoint 3 | Final |
|---|---|---|
| 8 order queries ("the lift **before** the bus", "**after** the bus") | 3 | 6 |
| 12 queries with nothing to find | 12 rejected | 12 rejected |

The nearest absent query scored -3.3, so the lower cut-off has little margin left.

## Two failures

[Probe results](results/checkpoint4/failure_probe.md), from `eval/probe_failures.py`.

**Q22, returned V2 @ 17 s, should be about 18 to 22 s.** "The bus crossing in front of the orange lift." At 17 s the bus is still approaching, and the lift is fully visible. The verifier says yes only there (0.2). At 18 and 19 s, when the bus does pass in front, it scores -7.3 and -6.5, because the bus hides the lift. The model checks that both objects are visible, not that one covers the other. The order part ("before the cyclist") is right.

**Q23, returned NOT_FOUND, should be V4 from 36 s.** "The customer upright again with the bag on their shoulder." Retrieval does propose V4 @ 56 s, which is correct, but the verifier rejects it (-4.8). The wording is a cause: "a person standing at a snack table with a black bag on their shoulder" scores 2.1 on the same frame. It also scores 3.7 at 30 s, though, when the bag is on the floor. Rewording would turn this into a match without making the check reliable, so I left it.

## An AI suggestion I rejected

The agent first proposed shrinking the verifier's images, the simplest speed-up. The 98-query comparison showed that 384 and 320 pixels each accepted two queries with nothing to find, with log-odds up to 6.1, so no cut-off could remove them. The suggestion was changed: small images may choose a candidate but never decide.

## Limits

- Still wrong: Q07, Q11, Q12, Q19 and Q23 are rejected although present. Q10, Q13 and Q22 return the wrong moment.
- Order is a ranking preference, not a proof. If Y never happens, X can still be returned. Motion and direction ("getting up", "walking left") are not checked, as each check sees one frame.
- One frame per second can miss events shorter than a second.
- All tests use the same four clips. Results on a new collection may be lower.

# Notes, checkpoint 2: small objects and interactions

Checkpoint 1 notes are in [results/checkpoint1/NOTES.md](results/checkpoint1/NOTES.md).

**Result.** 11 of 13 queries are correct, against 9 for the frozen baseline on the same four videos. Q01 is a solid fix. Q11 is a near-tie that could go either way. Q10 and Q13 still fail.

"Correct" means the returned frame lies inside the interval I labelled by eye (`eval/labels.json`).

## Order of work

1. Ran the checkpoint 1 code unchanged on all four videos and 13 queries.
2. Labelled the new events and wrote [the prediction](results/checkpoint2/prediction.md). Both are in commit `a003b43`, before any pipeline change.
3. Changed the pipeline, measured it, and checked the prediction.

## Before and after

[comparison.jpg](results/checkpoint2/comparison.jpg) shows the top three frames per query, before and after. "Evidence rank" is the position, out of 240 frames, of the best-ranked frame that shows the requested evidence.

| Query | Before | Evidence rank | After | Evidence rank |
|---|---|---|---|---|
| Q01 waiting area | V3 @ 12 s, **wrong** | 66 | V1 @ 42 s | 1 |
| Q02 bus | V2 @ 17 s | 1 | V2 @ 17 s | 1 |
| Q03 bicycle | V2 @ 35 s | 1 | V2 @ 38 s | 1 |
| Q04 pink bench | V1 @ 26 s | 1 | V1 @ 12 s | 1 |
| Q05 pedestrian | V2 @ 51 s | 1 | V2 @ 58 s | 1 |
| Q06 backpack | V1 @ 5 s | 1 | V1 @ 56 s | 1 |
| Q07 hydrant | V2 @ 55 s | 1 | V2 @ 42 s | 1 |
| Q08 dispensers | V3 @ 3 s | 1 | V3 @ 16 s | 1 |
| Q09 snacks | V4 @ 58 s | 1 | V4 @ 56 s | 1 |
| Q10 red top, left of chairs | V3 @ 53 s, **wrong** | 13 | V3 @ 48 s, **wrong** | 21 |
| Q11 bending over a bag | V1 @ 26 s, **wrong** | 67 | V4 @ 31 s | 1 (tie) |
| Q12 reaching for drinks | V3 @ 47 s | 1 | V3 @ 50 s | 1 |
| Q13 getting up | V4 @ 3 s, **wrong** | 22 | V4 @ 12 s, **wrong** | 14 |

Q06 to Q09 ask for objects that stay in view almost the whole clip, so for them "correct" mostly means the right video.

## What changed

1. **Smaller tiles.** 18 tiles of about 430 px instead of 8 of about 615 px, plus the whole frame as before.
2. **A better model.** SigLIP2 B/32 (256 px) instead of LAION CLIP B/32.
3. **Reuse.** The cameras do not move. A view is encoded again only if some part of it changed by more than 12 grey levels.

## Did the prediction hold?

The prediction was about tiles alone, so this keeps each model fixed and changes only the tiles (Q11, 1 fps, `python eval/probe_q11.py`):

| Model | Tiles | Best evidence frame | Best other frame | Margin | Answer |
|---|---|---|---|---|---|
| LAION B/32 | large | 0.236 | 0.260 | -0.024 | V1 @ 28 s |
| LAION B/32 | small | 0.252 | 0.264 | -0.012 | V4 @ 58 s |
| SigLIP2 B/32 | large | 0.095 | 0.105 | -0.010 | V4 @ 14 s |
| SigLIP2 B/32 | small | 0.121 | 0.120 | +0.000 | V4 @ 31 s |

| Prediction | Outcome |
|---|---|
| Small tiles lift the Q11 evidence more than other frames, and Q11 moves to V4 | Partly. The evidence gained more in both models, and LAION moved to V4, but to the wrong moment |
| Q13 does not become reliable | Held |
| Tiles do not fix Q01 | Held. LAION still answers with the gym. The new model fixed it |
| Encoding cost rises about three times unless unchanged tiles are skipped | Not tested as written: the large tiles were dropped, so there are 19 views, not 27 |

So my explanation was only half right. Size mattered, but the model mattered more.

## Choosing the model

One frame per second, scoring with the whole frame plus small tiles. "Mine" is 15 extra queries I wrote; they are harder and more specific.

| Model | Given (13) | Mine (15) | mAP |
|---|---|---|---|
| LAION CLIP B/32 | 9 | 8 | 0.569 |
| **SigLIP2 B/32, 256 px** | 11 | 9 | 0.669 |
| SigLIP2 B/16, 224 px | 11 | 10 | 0.701 |

Encoding the same 3,401 views took 142 s with SigLIP2 B/32 and 458 s with B/16. B/16 ranks better, but I did not think one more query out of 28 was worth three times the indexing. Adding the large tiles back raised mAP by 0.013 with no extra correct answer, for about 50% more encoding. Sampling LAION at 2 fps gave no more correct answers. Everything I tried is in [experiments.md](results/checkpoint2/experiments.md).

## Cost

| | Baseline | Improved | Improved, no reuse |
|---|---|---|---|
| Frames | 240 | 240 | 240 |
| Views encoded | 2,400 | 2,205 | 4,560 |
| Indexing time | 82 s | 138 s | 258 s |
| Index size | 2.5 MB | 3.4 MB | 7.0 MB |
| Warm query, median | 19 ms | 82 ms | 83 ms |
| Model weights in memory | 605 MB | 1,507 MB | 1,507 MB |

Indexing is 1.7 times slower and queries about four times slower. Queries are slower because SigLIP2 has a larger text encoder and always reads 64 tokens. Reuse roughly halves the encoding.

Timings vary with machine load: a repeat of the improved run took 115 s to index and 60 ms per query.

Device: CPU, AMD Ryzen 7 5800HS, 16 GB RAM, float32. Model: `google/siglip2-base-patch32-256`, revision `94dffa8cb1179de3e03f091dbc3917e5d5a9ae84`.

## Regressions and doubts

- **Q11 is not robust.** It wins by about 0.0004. With reuse off, the answer is V4 @ 55 s, which is wrong, and the score is 10 of 13. I tried other score weights and smoothing over neighbouring frames. None made Q11 correct both with and without reuse, so I left the scoring alone.
- **Reuse is an approximation.** With it off, Q07, Q08, Q11 and Q13 return a different frame. Q07 and Q08 stay correct and Q13 stays wrong; only Q11 changes from right to wrong.
- **Q03 is a weaker answer than before.** The cyclist is visible, but at the right edge of the frame, past the red car. The baseline frame showed them between the cars.
- **Q10's evidence dropped** from rank 13 to 21. The person in red is found, but behind the chairs instead of to the left of them. The model does not use the spatial relation.
- **Q13** returns the woman already standing, about 1.5 s after she gets up. One frame cannot separate getting up from standing. That needs several frames.
- I chose settings on the queries I report, so expect lower accuracy on new footage.

## Tests

`python -m pytest` runs 34 fast tests. The ones for failures found here:

- `test_a_few_missing_pixel_rows_do_not_add_tiles`: V4 is 1072 pixels high and got 12 tiles where a 1080-pixel frame gets 8.
- `test_reuse_notices_a_small_object_but_not_noise`: a small moving object must trigger encoding, and sensor noise must not.
- `test_unchanged_views_are_encoded_once`: reuse saves work and keeps scores the same.

# Notes, checkpoint 3: when to return nothing

Earlier notes: [checkpoint 1](results/checkpoint1/NOTES.md), [checkpoint 2](results/checkpoint2/NOTES.md).

**Result on the 20 supplied queries.** 14 are correct, against 13 for the frozen checkpoint 2 system. All 4 false matches are now rejected, but 3 correct matches are lost (Q07, Q11, Q12). On 28 fresh queries that played no part in choosing the rule, 24 are correct, against 10.

"Correct" means the frame lies inside the interval I labelled by eye, or `NOT_FOUND` when nothing in the clips matches.

## The rule

1. Retrieval is unchanged. It proposes the 3 best frames, at least 2 seconds apart.
2. For each, the best-matching tile is cut out with some surroundings (1.5 times its size). A small vision-language model, Qwen3.5-0.8B, is asked: *Does this image show the following: "..."? Every detail must match. Answer Yes or No.*
3. The evidence is the log-odds of "Yes" against "No". The candidate with the highest value is returned if it is above **-1.5**. Otherwise the answer is `NOT_FOUND`.

**Why not a threshold on the retrieval score?** I tried that first. On 30 calibration queries, a present query outscored an absent one only 38% of the time, which is worse than guessing. Six variants of the score did no better than 62% ([table](results/checkpoint3/score_rejection.md)). The score says which frame fits best, not whether any frame fits.

## How it was selected

| Step | Queries used | Outcome |
|---|---|---|
| Rule 1: 5 candidates, cut-off 0 | Calibration: D01-D15 present, N01-N15 absent | 10 of 15 present correct (baseline 9), 15 of 15 absent rejected |
| Rule 1 measured once | Supplied Q01-Q20, held-out H01-H10 and X01-X10 | All 14 absent rejected, but 5 correct matches lost |
| Rule 2: 3 candidates, cut-off -1.5 | All 70 queries above, now used as development data | 28 of 41 present correct (baseline 30), 29 of 29 absent rejected |
| Rule 2 measured once | **Fresh** F01-F14 present, Y01-Y14 absent | The table below |

The fresh queries were written and committed (`f9cbada`) before the rule was changed, and scored after it was frozen (`0082ddd`). The supplied 20 helped choose rule 2, so **their result is not an independent test. The fresh set is.** All labels are in `eval/labels.json` and `eval/rejection_labels.json`.

After rule 1 I thought matches were lost because a crop hides the scene, for example the parking lot around the hydrant. That was mostly wrong. Asking about the whole frame, or combining both, found at most one more match, accepted absent queries (N09, N11), and doubled the cost. Lowering the cut-off was simpler and better ([table](results/checkpoint3/rule_choice.md)). At 3 candidates, no development query with nothing to find scored above -3.7. The cut-off of -1.5 leaves a margin above that.

## Baseline and improved

| | Supplied, baseline | Supplied, improved | Fresh, baseline | Fresh, improved |
|---|---|---|---|---|
| Present, correct | 13 of 16 | 10 of 16 | 10 of 14 | 10 of 14 |
| Absent, rejected | 0 of 4 | 4 of 4 | 0 of 14 | 14 of 14 |
| **Total correct** | **13 of 20** | **14 of 20** | **10 of 28** | **24 of 28** |
| Correct matches lost | | Q07, Q11, Q12 | | F11 |
| Matches gained | | none | | F12 |

| Query | Expected | Baseline | Improved | Change |
|---|---|---|---|---|
| Q01 waiting area | V1 | V1 @ 42 s, correct | V1 @ 42 s, correct | |
| Q02 bus | V2 | V2 @ 17 s, correct | V2 @ 19 s, correct | |
| Q03 bicycle | V2 | V2 @ 38 s, correct | V2 @ 35 s, correct | |
| Q04 pink bench | V1 | V1 @ 12 s, correct | V1 @ 28 s, correct | |
| Q05 pedestrian | V2 | V2 @ 58 s, correct | V2 @ 56 s, correct | |
| Q06 camouflage backpack | V1 | V1 @ 56 s, correct | V1 @ 43 s, correct | |
| Q07 fire hydrant | V2 | V2 @ 42 s, correct | NOT_FOUND, wrong | **match lost** |
| Q08 drink dispensers | V3 | V3 @ 16 s, correct | V3 @ 16 s, correct | |
| Q09 orange snacks | V4 | V4 @ 56 s, correct | V4 @ 15 s, correct | |
| Q10 red top, left of chairs | V3, 0-12 s | V3 @ 48 s, wrong | V3 @ 46 s, wrong | |
| Q11 bending over a bag | V4, 26-36 s | V4 @ 31 s, correct | NOT_FOUND, wrong | **match lost** |
| Q12 reaching for drinks | V3, 43-54 s | V3 @ 50 s, correct | NOT_FOUND, wrong | **match lost** |
| Q13 getting up | V4, 9-10 s | V4 @ 12 s, wrong | V4 @ 8 s, wrong | |
| Q14 cyclist in the gym | nothing | V3 @ 50 s, wrong | NOT_FOUND, correct | false match rejected |
| Q15 sign on a pole | V1 | V1 @ 42 s, correct | V1 @ 9 s, correct | |
| Q16 yellow school bus | nothing | V2 @ 17 s, wrong | NOT_FOUND, correct | false match rejected |
| Q17 handbag | V1 | V1 @ 56 s, correct | V1 @ 58 s, correct | |
| Q18 motorcycle helmet | nothing | V4 @ 59 s, wrong | NOT_FOUND, correct | false match rejected |
| Q19 exchange over the table | V4, 51 s | V4 @ 38 s, wrong | NOT_FOUND, wrong | still missed |
| Q20 bicycle by the bench | nothing | V1 @ 26 s, wrong | NOT_FOUND, correct | false match rejected |

Per-query log-odds: [supplied](results/checkpoint3/supplied.json), [fresh](results/checkpoint3/final.json), [rule 1](results/checkpoint3/rule1). Frames: [contact_sheet.jpg](contact_sheet.jpg).

## Cost

On an 8-core laptop CPU:

| | Baseline | Improved |
|---|---|---|
| Median time per query | about 0.07 s | 7.2 s |
| Start-up of `search` | 4.8 s | 10.5 s |
| Index size | 3.4 MB | 47 MB |

`search` peaked at 5.9 GB of memory. The index now keeps a 720-pixel JPEG of each sampled frame, because `search` is not given the videos. Checking 5 candidates instead of 3 took 9.6 s for one more correct answer out of 41. `--candidates 0` turns rejection off and gives the baseline behaviour.

## Limits

- **Detailed and small-object queries are the ones wrongly rejected.** Q07 is a tiny hydrant. Q11 lists four details about one person. Q12 is a brief reach seen from across a gym. Q07 scores -6.4, well inside the range of absent queries. Q11 and Q12 score about -3.4, close to the highest absent ones (-3.7 in development, -3.9 in the fresh set), so a cut-off low enough to accept them would leave almost no margin.
- **The verifier can agree with a wrong frame.** Q10 passes with 0.99 although the person is not left of the chairs. It does not check positions reliably, and one frame cannot show "getting up" (Q13).
- **Order is not verified.** "After the bus and bicycle are gone" is still dropped from Q05, which passes by only 0.4.
- **All evidence comes from four clips.** The fresh queries are new, the footage is not. I wrote the absent queries, and real ones may be harder to reject. 14 of 14 rejected does not mean the error rate is zero.

## Tests

`python -m pytest` runs 39 fast tests. New ones cover the `NOT_FOUND` format, choosing a lower-ranked candidate that the verifier prefers, the crop staying inside the frame, and drawing `NOT_FOUND` on the contact sheet.

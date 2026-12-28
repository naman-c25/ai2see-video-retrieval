# Agent log

I used Claude Code as the coding agent.

## Checkpoint 1

**Instruction.** Complete stage 1 from the brief, precisely: index each video once, then search it for each query.

**Check.** Before any model was run, the agent watched the clips as frame sheets and wrote down when each event is visible (`eval/labels.json`). It then scored four models against those times. With the default model, Q05 (the pedestrian "after the bus and bicycle are gone") returned a bus or bicycle frame at every sampling rate and crop tried. Changing only the wording moved the answer to whichever object was named.

**Decision.** Drop "after/before ..." clauses before ranking, which returns the pedestrian at 51 s. Do not claim that order is understood: it is not checked, and that is recorded in the checkpoint 1 notes.

**Also caught.** The first run in a clean environment crashed on a missing package (Pillow) that the development environment happened to have. The code no longer needs it.

## Checkpoint 2

**Instruction.** Run the frozen baseline on the new queries first, write down a prediction for one miss, then change the pipeline and measure it.

**Check.** The improved run got Q11 right. The agent then rebuilt the index with tile reuse switched off, to confirm that reuse does not change answers. Q11 went back to a wrong frame: it had been winning by about 0.0004.

**Decision.** Report Q11 as a near-tie, not a fix. Score weights and smoothing over time were tried, and none made it stable in both runs, so the scoring was left alone instead of being tuned until Q11 passed.

**Also caught.** V4 is 1072 pixels high, not 1080, and a rounding rule gave it 12 tiles instead of 8. This is fixed and has a test.

## Checkpoint 3

**Instruction.** Save the frozen system's answers first, then add a way to reject requests with no match, tuned only on a labelled calibration set and measured on separate queries.

**Check.** The first rule looked perfect on calibration: every absent query rejected and no match lost. On queries it had not seen, it lost 5 correct matches. The agent blamed the crop for hiding the scene, then tested that on 70 queries. Showing the whole frame accepted absent queries and doubled the cost, so the explanation was mostly wrong.

**Decision.** Lower the cut-off and check fewer candidates instead. Because the first test queries had now been used, 28 new ones were written and committed before being scored. They are the independent result.

**Also caught.** Shrinking a larger verifier model to 8-bit numbers made it faster but pushed its answers towards the middle, and some flipped from no to yes. A comparison with the original model showed this. The smaller model now used runs unmodified.

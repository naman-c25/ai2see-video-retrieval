# Prediction, written before changing the pipeline

Baseline: the checkpoint 1 code (commit `b91f5d8`), run unchanged on all four videos and 13 queries.

**The miss: Q11.** "Find a person in a black jacket, green shoes and a high bun bending over a bag on the floor." The baseline returns V1 @ 26 s, people sitting in the waiting room. In the footage this happens in V4 from about 26 to 35 s.

**Why I think it happened.** The bending person and the bag cover roughly 90 x 200 pixels of a 1920 x 1072 frame. The baseline's tiles are 612 pixels wide and are shrunk to 224, so the person is about 33 x 73 pixels and the shoes are about 5. The clues that identify this moment are too small to read, so the score falls back on general content: people, dark clothes, bags, floor. V1 has more of that.

**The change.** Add a second level of smaller tiles (3 rows, about 430 pixels each). The person becomes about 1.4 times larger for the model.

**Predictions.**

1. The best V4 frame between 26 and 35 s gains more on Q11 than the best V1 frame does, and Q11 moves to V4.
2. Q13 (getting up from the chair) does not become reliable. It depends on a pose that lasts about 1.5 s, not on size.
3. Q01 (waiting area, now answered with the gym) is not fixed. It is a whole-scene question, and small tiles do not help with that.
4. Encoding cost rises about three times (27 views per frame instead of 9 or 10) unless unchanged tiles are skipped.

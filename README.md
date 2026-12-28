# Find the moment: text search over a video archive

Indexes a folder of videos once with a CLIP-style model (SigLIP2), then returns the single best frame (video ID and timestamp) for each text query.

## Setup

Python 3. Tested on 3.14 (Windows, CPU). No GPU needed.

    python -m venv .venv
    .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

`requirements.lock.txt` has the exact versions I ran. The first run downloads about 1.5 GB of model weights from Hugging Face.

## Run

Put the MP4s in `videos/` (git-ignored). The file name without its extension is the video ID.

    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

`search` reads only the index, so the videos are not needed. To draw the contact sheet and run the tests:

    python main.py sheet --videos videos --queries queries.json --answers answers.json --out contact_sheet.jpg
    python -m pytest

`--device cuda` or `mps` is picked automatically when present; only CPU has been tested.

## How it works

1. **Sample** one frame per second, read in order, keeping the decoder's own timestamp. `time_s` is seconds from the start of the supplied file.
2. **Embed** 19 views per 1080p frame: the whole frame, plus 18 overlapping square tiles so that small objects take up more of the model's input. A view that has not changed since it was last encoded reuses the earlier embedding.
3. **Clean the query**: remove "Find" or "Show me", and drop a trailing or leading "after/before ..." clause (see the [checkpoint 1 notes](results/checkpoint1/NOTES.md)).
4. **Rank** every frame of every video and return the highest.

### What the score means

`score` = 0.5 x cosine(query, whole frame) + 0.5 x the best cosine among that frame's views. It ranks frames within one query. It is not a probability, and scores of different queries are not comparable: correct answers here range from 0.07 to 0.18. `status` is always `FOUND` at this checkpoint, because there is no rejection step yet.

## Results at checkpoint 2

11 of 13 queries return a frame that shows the requested evidence, against 9 for the checkpoint 1 code on the same videos. Q10 and Q13 are wrong, and Q11 is right by a very small margin.

- [NOTES.md](NOTES.md): comparison, cost, regressions and doubts
- [contact_sheet.jpg](contact_sheet.jpg): the answer frame for each query
- [results/checkpoint2/comparison.jpg](results/checkpoint2/comparison.jpg): top three frames before and after
- Both sets of answers: [before](results/checkpoint2/baseline_answers.json), [after](results/checkpoint2/improved_answers.json)

To reproduce the baseline, check out commit `b91f5d8` and run the same two commands with the `queries.json` from this version.

## Layout

    main.py            command line
    vsearch/           sampling, tiling, encoder, index, search, contact sheet
    tests/             fast tests, no model or footage needed
    eval/              hand labels, experiments and comparisons (not used by main.py)
    results/           saved results for each checkpoint

## Credits

Footage: MEVA dataset, Kitware Inc. and IARPA, CC BY 4.0, excerpted by AI2SEE. The contact and comparison sheets contain scaled frames from it. Full notice in [CREDIT.txt](CREDIT.txt).
Model: [google/siglip2-base-patch32-256](https://huggingface.co/google/siglip2-base-patch32-256) (Apache 2.0; Tschannen et al., 2025), loaded with Hugging Face Transformers. Checkpoint 1 used [laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) (MIT). Method: Radford et al., [CLIP](https://arxiv.org/abs/2103.00020), 2021.

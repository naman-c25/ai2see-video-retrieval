# Find the moment: text search over a video archive

Indexes a folder of videos once with a CLIP-style model (SigLIP2), then returns the best frame (video ID and timestamp) for each text query, or `NOT_FOUND` when nothing matches.

## Setup

Python 3. Tested on 3.14 (Windows, CPU). No GPU needed. `search` needs about 6 GB of free memory.

    python -m venv .venv
    .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

`requirements.lock.txt` has the exact versions I ran. The first run downloads about 3.3 GB of model weights from Hugging Face.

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
4. **Rank** every frame of every video and keep the best 3.
5. **Verify** each one: a small vision-language model is shown the matching part of the frame and asked whether it shows the query. The most convincing frame is returned, or `NOT_FOUND` if none passes.

### What the score means

`score` is the verifier's probability of "Yes" against "No" for the returned frame, from 0 to 1. A match is accepted above 0.18 (log-odds of -1.5). It is not a calibrated probability: a wrong frame can score 0.99.

When no candidate passes, the answer is `{"id": "...", "status": "NOT_FOUND"}`.

With `--candidates 0` there is no verifier, `status` is always `FOUND`, and `score` is the retrieval score: 0.5 x cosine(query, whole frame) + 0.5 x the best cosine among that frame's views.

## Results at checkpoint 3

| | Baseline | Improved |
|---|---|---|
| 20 supplied queries, correct | 13 | 14 |
| False matches rejected | 0 of 4 | 4 of 4 |
| Correct matches lost | | 3 (Q07, Q11, Q12) |
| 28 fresh queries, not used for tuning, correct | 10 | 24 |

A query takes about 7 seconds on a laptop CPU, up from 0.07.

- [NOTES.md](NOTES.md): the rejection rule, how it was chosen, full comparison and limits
- [contact_sheet.jpg](contact_sheet.jpg): the answer for each query
- Both sets of answers: [before](results/checkpoint3/baseline_answers.json), [after](results/checkpoint3/improved_answers.json)

To reproduce the baseline, check out commit `7393628` and run the same two commands with the `queries.json` from this version.

## Layout

    main.py            command line
    vsearch/           sampling, tiling, encoder, index, search, verifier, contact sheet
    tests/             fast tests, no model or footage needed
    eval/              hand labels, experiments and comparisons (not used by main.py)
    results/           saved results for each checkpoint

## Credits

Footage: MEVA dataset, Kitware Inc. and IARPA, CC BY 4.0, excerpted by AI2SEE. The contact and comparison sheets contain scaled frames from it. Full notice in [CREDIT.txt](CREDIT.txt).
Retrieval model: [google/siglip2-base-patch32-256](https://huggingface.co/google/siglip2-base-patch32-256) (Apache 2.0; Tschannen et al., 2025), loaded with Hugging Face Transformers. Verifier: [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (Apache 2.0). Checkpoint 1 used [laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) (MIT). Method: Radford et al., [CLIP](https://arxiv.org/abs/2103.00020), 2021.

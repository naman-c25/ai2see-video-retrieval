# Find the moment: text search over a video archive

Indexes a folder of videos once with a CLIP model, then returns the single best frame (video ID and timestamp) for each text query.

## Setup

Python 3. Tested on 3.14 (Windows, CPU). No GPU needed.

    python -m venv .venv
    .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

`requirements.lock.txt` has the exact versions I ran. The first run downloads about 600 MB of model weights from Hugging Face.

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
2. **Embed** nine views per 1080p frame: the whole frame, plus eight overlapping square tiles so that small objects take up more of the model's input.
3. **Clean the query**: remove "Find" or "Show me", and drop a trailing or leading "after/before ..." clause (see [NOTES.md](NOTES.md)).
4. **Rank** every frame of every video and return the highest.

### What the score means

`score` = 0.5 x cosine(query, whole frame) + 0.5 x the best cosine among that frame's views. It ranks frames within one query. It is not a probability, and scores of different queries are not comparable: correct answers here range from 0.23 to 0.33. `status` is always `FOUND` at this checkpoint, because there is no rejection step yet.

## Results

| Query | Answer | Checked by eye |
|---|---|---|
| Q01 waiting area | V1 @ 25 s | correct |
| Q02 white bus | V2 @ 17 s | correct |
| Q03 bicycle | V2 @ 35 s | correct |
| Q04 pink bench | V1 @ 26 s | correct |
| Q05 pedestrian | V2 @ 51 s | correct |

See [contact_sheet.jpg](contact_sheet.jpg) for the frames and [NOTES.md](NOTES.md) for measurements, experiments and known weaknesses.

## Layout

    main.py            command line
    vsearch/           sampling, tiling, encoder, index, search, contact sheet
    tests/             fast tests, no model or footage needed
    eval/              hand labels, model comparison and the Q05 test (not used by main.py)

## Credits

Footage: MEVA dataset, Kitware Inc. and IARPA, CC BY 4.0, excerpted by AI2SEE. The contact sheet contains scaled frames from it. Full notice in [CREDIT.txt](CREDIT.txt).
Model: [laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) (MIT), loaded with Hugging Face Transformers. Method: Radford et al., [CLIP](https://arxiv.org/abs/2103.00020), 2021.

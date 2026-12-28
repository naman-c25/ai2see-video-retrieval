# Changelog

## Checkpoint 4

- "X after Y" and "X before Y" are ranked by event order instead of dropping Y.
- Two-step verification: all candidates at 256 pixels, then the best at 448. `--preview-size 0` turns it off.
- The acceptance cut-off is -3 instead of -1.5.
- New: `eval/benchmark.py`. The index format is unchanged.

## Checkpoint 3

- `search` verifies the best 3 candidates with Qwen3.5-0.8B and returns `NOT_FOUND` when none passes. New options: `--candidates`, `--threshold`, `--verifier`.
- `score` is now the verifier's probability of "Yes". `--candidates 0` restores the old behaviour and score.
- The index stores a 720-pixel JPEG of every sampled frame.
- The contact sheet shows `NOT_FOUND` answers.
- New dependencies: pillow, torchvision.
- Index format 3. Older indexes must be rebuilt.

## Checkpoint 2

- Model: SigLIP2 B/32 at 256 px replaces LAION CLIP B/32.
- Tiles: 3 rows (18 small tiles) replace 2 rows (8 large tiles). `--tile-rows` accepts several values.
- Views that have not changed since they were last encoded reuse the earlier embedding (`--reuse-threshold`).
- Fixed: a frame a few pixels short of 1080 got an extra row of tiles.
- Index format 2. Indexes from checkpoint 1 must be rebuilt.

## Checkpoint 1

- `index`, `search` and `sheet` commands.
- LAION CLIP ViT-B/32, 1 frame per second, whole frame plus eight tiles.
- Order clauses ("after the bus is gone") are dropped before ranking.

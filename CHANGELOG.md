# Changelog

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

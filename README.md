# Bangkok CCTV road-region vehicle counts

This repository preserves the code for the 8 November 2026 Bangkok CCTV road-region run, originally recorded as `2026-11-08T091119.7638-2a2e9d`. All 21 pipeline source files match the hashes in the original run manifest. The original region configuration specifies the road polygons and which images can use them.

YOLO26x ran at 960 pixels on Apple MPS. The pipeline counted cars, motorcycles, buses and trucks at confidence 0.25. Of 61,319 observations, 6,694 had usable counts across 95 cameras. Missing counts are null. The other November 9 project counted vehicles across the whole image.

## Reproduce the tables

Use Python 3.11 or 3.12 with uv on an Apple Silicon Mac. Place the course image archive at `data/raw/cctv_images.zip` and the camera metadata at `data/raw/cctv_info.csv`. From the repository root, run

```sh
uv sync --locked
uv run python scripts/download_models.py --model yolo26x
uv run python -m bkk_cctv run --config configs/phase2.yaml
uv run python scripts/add_landmarks.py
```

The pipeline writes per-image counts to `data/releases/<run-id>/tables/traffic_features.parquet`. The final command joins the counted rows to the bundled Wikidata snapshots and writes `reports/phase2/traffic_with_context.csv` and its Parquet equivalent. Wikidata contributors supplied the geographic context under CC0. The 85 cameras added in phase two have limited sample coverage.

The historical source hashes, table checksums and environment are in [reference/run.json](reference/run.json). The dependency lock comes from the archived source bundle and has a different checksum from the one recorded during inference. A fresh execution generates new run identifiers. Run `uv run pytest` for the packaged pipeline tests.

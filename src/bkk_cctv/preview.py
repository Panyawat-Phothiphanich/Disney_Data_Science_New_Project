"""Annotated source-image evidence for a specific processing run."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageOps

from .config import PipelineConfig
from .storage import read_json, read_table
from .regions import vertices


def export_previews(config: PipelineConfig, work: Path, per_camera: int = 6) -> Path:
    images = {r["image_id"]: r for r in read_table(work, "images")}
    regions = {r["region_version_id"]: r for r in read_table(work, "camera_regions")}
    features = read_table(work, "traffic_features")
    root = Path(read_json(work / "inventory_summary.json")["raw_root"])
    groups = defaultdict(list)
    for row in features:
        if row["eligible_spatial"]:
            groups[row["camera_id"]].append(row)
    selected = []
    for group in groups.values():
        group.sort(key=lambda r: r["observed_at_utc"])
        n = min(per_camera, len(group))
        indices = [round(i * (len(group) - 1) / (n - 1)) for i in range(n)] if n > 1 else [0]
        selected.extend(group[i] for i in indices)
    keys = {r["inference_key"] for r in selected}
    boxes = defaultdict(list)
    for batch in pq.ParquetFile(work / "tables/detections.parquet").iter_batches(batch_size=8192):
        for box in batch.to_pylist():
            if box["inference_key"] in keys:
                boxes[box["inference_key"]].append(box)
    output = config.path("reports") / work.name / "detections"
    output.mkdir(parents=True, exist_ok=True)
    sheets = defaultdict(list)
    for row in selected:
        source = images[row["image_id"]]
        with Image.open(root / source["source_path"]) as original:
            im = ImageOps.exif_transpose(original).convert("RGB").resize((640, 480))
        draw = ImageDraw.Draw(im)
        region = regions[row["region_version_id"]]
        points = [(x * 640, y * 480) for x, y in vertices(region["polygon_normalized"])]
        draw.line(points + [points[0]], fill="#31ebbc", width=3)
        for box in boxes[row["inference_key"]]:
            c = box["mapped_class"]
            if c not in config.count_thresholds or box["confidence"] < config.count_thresholds[c]:
                continue
            coords = [
                box["x1"] / source["width_px"] * 640,
                box["y1"] / source["height_px"] * 480,
                box["x2"] / source["width_px"] * 640,
                box["y2"] / source["height_px"] * 480,
            ]
            from .regions import contains_detection

            included = contains_detection(box, region, source["width_px"], source["height_px"])
            color = "#ffdc57" if included else "#e78c95"
            draw.rectangle(coords, outline=color, width=2)
            draw.text((coords[0], max(0, coords[1] - 12)), f"{c} {box['confidence']:.2f}", fill=color)
        caption = Image.new("RGB", (640, 520), "#11253a")
        caption.paste(im, (0, 0))
        draw = ImageDraw.Draw(caption)
        draw.text(
            (10, 487),
            f"Camera {row['camera_id']} | {source['raw_timestamp_text']} | visible vehicles: {row['vehicle_count']}",
            fill="white",
        )
        draw.text(
            (10, 503), "Yellow: counted | Pink: outside ROI | Provisional detector output", fill="#b4c7d8"
        )
        caption.save(output / (row["image_id"][:16] + ".jpg"), quality=92)
        sheets[row["camera_id"]].append(caption)
    for camera, panels in sheets.items():
        sheet = Image.new("RGB", (1280, 520 * ((len(panels) + 1) // 2)), "#edf1f5")
        for i, panel in enumerate(panels):
            sheet.paste(panel, ((i % 2) * 640, (i // 2) * 520))
        sheet.save(output / f"camera-{camera}.jpg", quality=90)
    return output

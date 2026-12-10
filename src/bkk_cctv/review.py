"""Offline, self-contained ROI and manual-label workbench plus contact sheets."""

from __future__ import annotations

import base64
import io
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from .config import PipelineConfig
from .regions import load_regions, match_regions
from .storage import atomic_json, read_json, read_table


def build_review(
    config: PipelineConfig, work: Path, per_camera: int = 12, cameras: list[str] | None = None
) -> Path:
    if per_camera < 1:
        raise ValueError("per-camera must be positive")
    root = Path(read_json(work / "inventory_summary.json")["raw_root"])
    images = read_table(work, "images")
    regions = load_regions(config.path(config.regions))
    region_members = {r["region_version_id"]: [] for r in regions}
    for row in images:
        for region in match_regions(row, regions):
            region_members[region["region_version_id"]].append(row["image_id"])
    qualities = (
        {r["image_id"]: r for r in read_table(work, "quality_results")}
        if (work / "tables/quality_results.parquet").exists()
        else {}
    )
    by_camera = defaultdict(list)
    for image in images:
        if image["decode_status"] == "success" and (not cameras or image["camera_id"] in cameras):
            by_camera[image["camera_id"]].append(image)
    output = config.path("reports") / work.name / "review"
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    label_queue = []
    split_path = config.path("reports") / work.name / "labels/split_manifest.json"
    splits = {r["image_id"]: r for r in read_json(split_path)["samples"]} if split_path.exists() else {}
    for camera, group in sorted(by_camera.items(), key=lambda x: str(x[0])):
        group.sort(key=lambda x: x["source_path"])
        selected = (
            [
                group[round(i * (len(group) - 1) / (min(len(group), per_camera) - 1))]
                for i in range(min(len(group), per_camera))
            ]
            if min(len(group), per_camera) > 1
            else group[:1]
        )
        sheet = Image.new("RGB", (960, 280 * ((len(selected) + 2) // 3)), (238, 240, 244))
        draw = ImageDraw.Draw(sheet)
        for j, image in enumerate(selected):
            with Image.open(root / image["source_path"]) as original:
                from PIL import ImageOps

                im = ImageOps.exif_transpose(original).convert("RGB")
                preview = im.copy()
                preview.thumbnail((320, 240))
                x = (j % 3) * 320
                y = (j // 3) * 280
                sheet.paste(preview, (x, y))
                q = qualities.get(image["image_id"], {})
                caption = (
                    f"{camera} | {image['raw_timestamp_text']} | {q.get('quality_status', 'unreviewed')}"
                )
                draw.text((x + 4, y + 242), caption, fill=(20, 25, 35))
                draw.text((x + 4, y + 258), ", ".join(q.get("quality_flags", []))[:47], fill=(120, 35, 35))
                data = io.BytesIO()
                im.save(data, format="JPEG", quality=85)
            entry = {
                k: image[k]
                for k in [
                    "image_id",
                    "camera_id",
                    "source_path",
                    "width_px",
                    "height_px",
                    "content_sha256",
                    "raw_timestamp_text",
                ]
            }
            entry.update(
                data="data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode(),
                quality=q.get("quality_status", "unreviewed"),
                flags=q.get("quality_flags", []),
                split=splits.get(image["image_id"], {}).get("split", "development"),
                group_id=splits.get(image["image_id"], {}).get("group_id", "unassigned"),
            )
            matches = match_regions(image, regions, "road_total")
            entry["approved_region"] = matches[0] if matches else None
            entries.append(entry)
            label_queue.append(
                dict(
                    image_id=image["image_id"],
                    camera_id=camera,
                    content_sha256=image["content_sha256"],
                    source_path=image["source_path"],
                    state="unreviewed",
                )
            )
        sheet.save(output / f"camera-{camera}.jpg", quality=90)
    atomic_json(output / "label_queue.json", label_queue)
    template = Path(__file__).with_name("review_template.html").read_text()
    payload = json.dumps(entries, ensure_ascii=False).replace("</", "<\\/")
    originals = json.dumps(
        dict(regions=regions, members=region_members), ensure_ascii=False, default=str
    ).replace("</", "<\\/")
    (output / "index.html").write_text(
        template.replace("__REVIEW_DATA__", payload).replace("__ORIGINAL_REGIONS__", originals)
    )
    return output / "index.html"

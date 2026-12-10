"""Deterministic labeling queues grouped by camera/day and stale/duplicate evidence."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import PipelineConfig, digest
from .storage import atomic_json, read_table


def prepare_label_queue(
    config: PipelineConfig, work: Path, per_camera: int = 40, cameras: list[str] | None = None
) -> Path:
    if per_camera < 1:
        raise ValueError("Sample count must be positive")
    images = read_table(work, "images")
    quality = {r["image_id"]: r for r in read_table(work, "quality_results")}
    by_camera = defaultdict(list)
    for row in images:
        if row["decode_status"] == "success" and (not cameras or row["camera_id"] in cameras):
            by_camera[row["camera_id"]].append(row)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    # Whole camera-days are indivisible, and known repeated/stale groups can link days.
    hashes = {}
    stales = {}
    group_for = {}
    for row in images:
        time = row["observed_at_utc"]
        day = str(time.astimezone(ZoneInfo("Asia/Bangkok")).date()) if time else row["observation_id"]
        group = (row["camera_id"] or "unknown") + ":" + day
        find(group)
        group_for[row["image_id"]] = group
        key = (row["camera_id"], row["content_sha256"])
        if key in hashes:
            union(group, hashes[key])
        else:
            hashes[key] = group
        stale = quality.get(row["image_id"], {}).get("stale_group_id")
        if stale:
            if stale in stales:
                union(group, stales[stale])
            else:
                stales[stale] = group
    selected = []
    for camera, group in sorted(by_camera.items()):
        group.sort(key=lambda x: x["source_path"])
        count = min(per_camera, len(group))
        indices = (
            [round(i * (len(group) - 1) / (count - 1)) for i in range(count)]
            if count > 1
            else [len(group) // 2]
        )
        for i in indices:
            row = group[i]
            group_id = digest(find(group_for[row["image_id"]]))
            split = (
                "evaluation" if int(digest((config.seed, group_id))[:8], 16) / 2**32 < 0.4 else "development"
            )
            selected.append(
                dict(
                    image_id=row["image_id"],
                    camera_id=camera,
                    source_path=row["source_path"],
                    group_id=group_id,
                    split=split,
                    adjudicated=False,
                    annotator="",
                    quality_label="",
                    region_version_id="",
                    car_count=None,
                    motorcycle_count=None,
                    bus_count=None,
                    truck_count=None,
                    vehicle_count=None,
                    state="unreviewed",
                )
            )
    output = config.path("reports") / work.name / "labels"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "labels.csv").exists():
        raise ValueError(f"Label queue already exists; preserve manual work at {output}")
    if selected:
        with (output / "labels.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(selected[0]))
            writer.writeheader()
            writer.writerows(selected)
    atomic_json(
        output / "split_manifest.json",
        dict(
            seed=config.seed,
            algorithm="camera-day-union-v1",
            samples=[{k: r[k] for k in ["image_id", "group_id", "split"]} for r in selected],
            state="Independent manual labels required; blank counts are intentional, not predicted truth.",
        ),
    )
    return output

"""Quality-aware per-acquisition counts; failed images never become empty roads."""

from collections import defaultdict

import pyarrow.parquet as pq

from .config import PipelineConfig, digest
from .detector import TARGETS
from .regions import contains_detection, match_regions
from .storage import read_table, write_table


def materialize_features(config: PipelineConfig, work, run_id, regions):
    images = {r["image_id"]: r for r in read_table(work, "images")}
    cameras = {r["camera_id"] for r in read_table(work, "cameras")}
    quality = {r["image_id"]: r for r in read_table(work, "quality_results")}
    inference = {r["image_id"]: r for r in read_table(work, "inference_results")}
    consumers = defaultdict(list)
    version = digest(dict(thresholds=config.count_thresholds, regions=regions, algorithm="anchor-bottom-v1"))
    rows = []
    for obs in read_table(work, "observations"):
        image = images.get(obs["selected_image_id"])
        q = quality.get(obs["selected_image_id"], {})
        inf = inference.get(obs["selected_image_id"], {})
        roi_ids = sorted({r["roi_id"] for r in regions if r["camera_id"] == obs["camera_id"]}) or [
            "road_total"
        ]
        for roi in roi_ids:
            matched = match_regions(image, regions, roi) if image else []
            region = matched[0] if len(matched) == 1 else None
            reasons = []
            if obs["identity_status"] != "verified" or obs["camera_id"] not in cameras:
                reasons.append("blocked_identity")
            if q.get("quality_status") != "usable":
                reasons.append("blocked_quality")
            if region is None or inf.get("max_det_reached"):
                reasons.append("blocked_region")
            if inf.get("status") != "success":
                reasons.append("failed_inference")
            spatial = not reasons
            if obs["timestamp_status"] != "verified" or obs["observed_at_utc"] is None:
                reasons.append("blocked_time")
            temporal = not reasons
            row = dict(
                observation_id=obs["observation_id"],
                roi_id=roi,
                image_id=obs["selected_image_id"],
                camera_id=obs["camera_id"],
                camera_view_id=region["camera_view_id"] if region else None,
                region_version_id=region["region_version_id"] if region else None,
                observed_at_utc=obs["observed_at_utc"],
                inference_key=inf.get("inference_key"),
                feature_version=version,
                quality_status=q.get("quality_status", "review"),
                feature_status=reasons[0] if reasons else "accepted",
                eligible_spatial=spatial,
                eligible_temporal=temporal,
                exclusion_reasons=reasons,
            )
            for c in TARGETS:
                row[c + "_count"] = 0 if spatial else None
            row["vehicle_count"] = 0 if spatial else None
            rows.append(row)
            if spatial:
                consumers[inf["inference_key"]].append((row, image, region))
    # Bounded batches avoid loading millions of detections into Python at once.
    for batch in pq.ParquetFile(work / "tables/detections.parquet").iter_batches(batch_size=8192):
        for box in batch.to_pylist():
            c = box["mapped_class"]
            if c not in TARGETS or box["confidence"] < config.count_thresholds[c]:
                continue
            for row, image, region in consumers.get(box["inference_key"], []):
                if contains_detection(box, region, image["width_px"], image["height_px"]):
                    row[c + "_count"] += 1
                    row["vehicle_count"] += 1
    write_table(work, "traffic_features", rows, run_id)

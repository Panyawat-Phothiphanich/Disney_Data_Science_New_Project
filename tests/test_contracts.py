from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import yaml

from bkk_cctv.config import Quality, Source, digest, load_config
from bkk_cctv.detector import InferenceCache, inference_key
from bkk_cctv.inventory import safe_members
from bkk_cctv.observations import resolve_observations
from bkk_cctv.pipeline import begin_run, execute_stage, open_run, publish_release, run_all
from bkk_cctv.quality import base_decision, image_metrics
from bkk_cctv.query import connect_release, load_traffic
from bkk_cctv.regions import contains_detection, load_regions
from bkk_cctv.storage import read_json, read_table, write_table
from bkk_cctv.timestamps import parse_source_identity
from conftest import FixtureDetector


def test_end_to_end_real_files_and_queries(sample_project):
    detector = FixtureDetector()
    release = run_all(sample_project, sample_project.parent.parent, detector=detector)
    assert detector.calls == 1
    manifest = read_json(release / "manifest.json")
    assert manifest["validation_status"] == "provisional"
    assert manifest["empirical"]["status"] == "not_evaluated"
    images = read_table(release, "images")
    assert len(images) == 5
    features = read_table(release, "traffic_features")
    assert len(features) == 4
    accepted = [r for r in features if r["eligible_temporal"]]
    assert len(accepted) == 1 and accepted[0]["vehicle_count"] == 1
    assert all(r["vehicle_count"] is None for r in features if not r["eligible_spatial"])
    df = load_traffic(release)
    assert str(df["vehicle_count"].dtype) == "Int32"
    assert len(df) == 1
    con = connect_release(release)
    hourly = con.execute("SELECT * FROM v_hourly_traffic ORDER BY camera_id,hour_local").fetchdf()
    con.close()
    invalid_hour = hourly[(hourly["camera_id"] == "1") & (hourly["hour_local"].dt.hour == 7)]
    assert invalid_hour["n_acquisitions"].sum() == 2
    assert len(read_table(release, "inference_results")) == 5


def test_successful_empty_road_is_zero(sample_project):
    release = run_all(sample_project, sample_project.parent.parent, detector=FixtureDetector(empty=True))
    good = [r for r in read_table(release, "traffic_features") if r["eligible_temporal"]]
    assert good[0]["vehicle_count"] == 0
    assert read_table(release, "detections") == []


def test_failed_inference_is_null(sample_project):
    release = run_all(sample_project, sample_project.parent.parent, detector=FixtureDetector(fail=True))
    rows = read_table(release, "traffic_features")
    assert not any(r["eligible_spatial"] for r in rows)
    assert all(r["vehicle_count"] is None for r in rows)
    assert any(r["status"] == "failed" for r in read_table(release, "inference_results"))


def test_cached_resume_does_not_duplicate(sample_project):
    config, work, run = begin_run(sample_project)
    for stage in ["inventory", "quality", "infer"]:
        execute_stage(stage, config, work, run, FixtureDetector())
    detector = FixtureDetector(fail=True)
    execute_stage("infer", config, work, run, detector)
    assert detector.calls == 0
    assert sum(r["cache_hit"] for r in read_table(work, "inference_results")) == 1
    assert len(read_table(work, "detections")) == 1
    for stage in ["features", "validate"]:
        execute_stage(stage, config, work, run)
    release = publish_release(config, work, run)
    assert len(load_traffic(release)) == 1
    with pytest.raises(ValueError):
        execute_stage("quality", config, work, run)


def test_failed_publication_keeps_previous_pointer(sample_project):
    root = sample_project.parent.parent
    release = run_all(sample_project, root, detector=FixtureDetector())
    pointer = (root / "data/current_release.json").read_text()
    config, work, run = begin_run(sample_project)
    for stage in ["inventory", "quality", "infer", "features", "validate"]:
        execute_stage(stage, config, work, run, FixtureDetector())
    features = read_table(work, "traffic_features")
    features[0]["vehicle_count"] = -99
    write_table(work, "traffic_features", features, run)
    with pytest.raises(ValueError):
        publish_release(config, work, run)
    assert (root / "data/current_release.json").read_text() == pointer
    assert len(load_traffic(release)) == 1


def test_snapshot_checksum_detects_tampering(sample_project):
    release = run_all(sample_project, sample_project.parent.parent, detector=FixtureDetector())
    with (release / "tables/images.parquet").open("ab") as f:
        f.write(b"tamper")
    with pytest.raises(ValueError, match="checksum"):
        connect_release(release)


def test_model_floor_invalidates_cache(sample_project):
    c = load_config(sample_project)
    image = {"content_sha256": "a"}
    key = inference_key(image, c)
    c.detector.retain_confidence_min = 0.05
    assert inference_key(image, c) != key


def test_corrupt_cache_is_not_success(tmp_path):
    cache = InferenceCache(tmp_path)
    key = digest("key")
    cache.put_batch({key: dict(boxes=[], timing={})})
    assert cache.get(key)["boxes"] == []
    batch = next((tmp_path / "batches").glob("*.json"))
    batch.write_text("{}")
    assert cache.get(key) is None


@pytest.mark.parametrize("bad", ["../escape.png", "/absolute.png", "a/../../bad.png", "C:/bad.png"])
def test_zip_traversal_rejected(bad):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr(bad, b"x")
    data.seek(0)
    with zipfile.ZipFile(data) as z:
        with pytest.raises(ValueError):
            safe_members(z, 1000)


def test_normalized_zip_collision():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as z:
        z.writestr("A/a.png", b"a")
        z.writestr("a/A.png", b"b")
    data.seek(0)
    with zipfile.ZipFile(data) as z:
        with pytest.raises(ValueError):
            safe_members(z, 1000)


@pytest.mark.parametrize("level,flag", [(255, "blank_white"), (0, "blank_black")])
def test_blank_rejected(level, flag):
    p = Quality()
    m, _ = image_metrics(np.full((240, 320, 3), level, np.uint8), p)
    state, flags = base_decision(m, 320, 240, p)
    assert state == "invalid" and flag in flags


def test_offline_bars_rejected():
    colors = np.array(
        [[255, 255, 255], [255, 255, 0], [0, 255, 255], [0, 255, 0], [255, 0, 255], [255, 0, 0], [0, 0, 255]],
        np.uint8,
    )
    rgb = np.repeat(np.repeat(colors[None, :, :], 40, axis=1), 240, axis=0)
    p = Quality()
    m, _ = image_metrics(rgb, p)
    state, flags = base_decision(m, 280, 240, p)
    assert state == "invalid" and "offline_color_bars" in flags


def test_timestamp_no_mtime_fallback():
    result = parse_source_identity("1_road_missing.jpg", Source())
    assert result["observed_at_utc"] is None and result["timestamp_status"] == "missing"
    source = Source(filename_regex=r"(?P<camera_id>\d+)_(?P<timestamp>\d{8}_\d{6})", timestamp_verified=True)
    result = parse_source_identity("1_20260825_070000.jpg", source)
    assert result["observed_at_utc"] == datetime(2026, 8, 25, 0, tzinfo=timezone.utc)
    assert parse_source_identity("1_20261325_070000.jpg", source)["timestamp_status"] == "invalid"


def test_stale_captures_are_not_aliases():
    rows = []
    for i in [0, 1]:
        rows.append(
            dict(
                image_id=str(i),
                source_path=str(i),
                dataset_id="d",
                camera_id="1",
                content_sha256="same",
                observed_at_utc=datetime(2026, 8, 25, i, tzinfo=timezone.utc),
                timestamp_status="verified",
            )
        )
    assert len(resolve_observations(rows, True, "v1")) == 2
    rows[1]["observed_at_utc"] = rows[0]["observed_at_utc"]
    assert len(resolve_observations(rows, True, "v1")) == 1
    rows[1]["content_sha256"] = "different"
    assert resolve_observations(rows, True, "v1")[0]["selected_image_id"] is None


def test_polygon_boundary_and_outside():
    region = {"polygon_normalized": [dict(x=0, y=0), dict(x=0.5, y=0), dict(x=0.5, y=1), dict(x=0, y=1)]}
    assert contains_detection(dict(x1=40, x2=60, y2=100), region, 100, 100)
    assert not contains_detection(dict(x1=60, x2=80, y2=100), region, 100, 100)


def test_overlapping_regions_rejected(sample_project):
    p = sample_project.parent / "regions.json"
    regions = json.loads(p.read_text())
    regions.append({**regions[0], "region_version_id": "duplicate"})
    p.write_text(json.dumps(regions))
    with pytest.raises(ValueError):
        load_regions(p)


def test_validated_release_requires_labels(sample_project):
    raw = yaml.safe_load(sample_project.read_text())
    raw["validation"]["status"] = "validated"
    sample_project.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="validation gates"):
        run_all(sample_project, sample_project.parent.parent, detector=FixtureDetector())


def test_frozen_run_config_cannot_be_edited(sample_project):
    config, work, run = begin_run(sample_project)
    raw = read_json(work / "config.json")
    raw["seed"] = 999
    (work / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        open_run(sample_project.parent.parent, run)


def test_query_rejects_naive_time(sample_project):
    release = run_all(sample_project, sample_project.parent.parent, detector=FixtureDetector())
    with pytest.raises(ValueError):
        load_traffic(release, start_utc=datetime(2026, 1, 1))


def test_scene_aspect_change_blocks_region(sample_project):
    from bkk_cctv.regions import match_regions

    regions = load_regions(sample_project.parent / "regions.json")
    image = dict(
        camera_id="1", image_id="x", observed_at_utc=datetime.now(timezone.utc), width_px=640, height_px=360
    )
    assert match_regions(image, regions) == []


def test_roi_change_reuses_detections(sample_project):
    config, work, run = begin_run(sample_project)
    for stage in ["inventory", "quality", "infer"]:
        execute_stage(stage, config, work, run, FixtureDetector())
    from bkk_cctv.features import materialize_features

    regions = load_regions(config.path(config.regions))
    regions[0]["polygon_normalized"] = [dict(x=0.8, y=0), dict(x=1, y=0), dict(x=1, y=1), dict(x=0.8, y=1)]
    materialize_features(config, work, run, regions)
    good = [r for r in read_table(work, "traffic_features") if r["eligible_spatial"]]
    assert good[0]["vehicle_count"] == 0
    assert len(read_table(work, "detections")) == 1


def test_review_snapshot_cannot_be_edited(sample_project):
    config, work, run = begin_run(sample_project)
    config.path(config.overrides).write_text("{}\n")
    with pytest.raises(ValueError, match="snapshot"):
        open_run(sample_project.parent.parent, run)


def test_interrupted_batch_recovers_committed_cache(sample_project):
    from conftest import jpeg

    raw = yaml.safe_load(sample_project.read_text())
    raw["detector"]["batch_size"] = 1
    archive = Path(raw["source"]["archive"])
    with zipfile.ZipFile(archive, "a") as z:
        z.writestr(
            "images/1/1_road_20260825_080000.png",
            jpeg(np.random.default_rng(44).integers(50, 200, (240, 320, 3), dtype=np.uint8)),
        )
    sample_project.write_text(yaml.safe_dump(raw))
    config, work, run = begin_run(sample_project)
    for stage in ["inventory", "quality"]:
        execute_stage(stage, config, work, run)

    class InterruptDetector(FixtureDetector):
        def predict(self, paths):
            if self.calls == 1:
                raise KeyboardInterrupt("Simulated interruption after a committed batch")
            return super().predict(paths)

    with pytest.raises(KeyboardInterrupt):
        execute_stage("infer", config, work, run, InterruptDetector())
    detector = FixtureDetector()
    execute_stage("infer", config, work, run, detector)
    results = read_table(work, "inference_results")
    assert sum(r["cache_hit"] for r in results) == 1
    assert detector.calls == 1
    assert len(read_table(work, "detections")) == 2


def test_frozen_sequence_is_review_not_empty(sample_project):
    raw = yaml.safe_load(sample_project.read_text())
    archive = Path(raw["source"]["archive"])
    with zipfile.ZipFile(archive) as z:
        data = z.read("images/1/1_road_20260825_070000.png")
    with zipfile.ZipFile(archive, "a") as z:
        for t in ["080000", "081500", "083000"]:
            z.writestr(f"images/1/1_road_20260825_{t}.png", data)
    config, work, run = begin_run(sample_project)
    for stage in ["inventory", "quality"]:
        execute_stage(stage, config, work, run)
    frozen = [r for r in read_table(work, "quality_results") if "suspected_frozen" in r["quality_flags"]]
    assert len(frozen) == 3
    assert all(r["quality_status"] == "review" for r in frozen)


def test_label_queue_groups_do_not_cross_splits(sample_project):
    from bkk_cctv.sampling import prepare_label_queue

    config, work, run = begin_run(sample_project)
    for stage in ["inventory", "quality"]:
        execute_stage(stage, config, work, run)
    output = prepare_label_queue(config, work, per_camera=10)
    manifest = read_json(output / "split_manifest.json")
    groups = {}
    for row in manifest["samples"]:
        groups.setdefault(row["group_id"], set()).add(row["split"])
    assert all(len(s) == 1 for s in groups.values())


def test_box_matching_does_not_double_count():
    from bkk_cctv.evaluation import box_metrics

    box = dict(image_id="a", mapped_class="car", x1=0, y1=0, x2=10, y2=10)
    result = box_metrics([box], [dict(box, confidence=0.9), dict(box, confidence=0.8)])
    assert result["classes"]["car"]["tp"] == 1
    assert result["classes"]["car"]["fp"] == 1
    assert result["classes"]["car"]["precision"] == 0.5


def test_empirical_gates_require_matching_manual_counts(sample_project):
    import csv

    config, work, run = begin_run(sample_project)
    for stage in ["inventory", "quality", "infer", "features"]:
        execute_stage(stage, config, work, run, FixtureDetector())
    rows = read_table(work, "traffic_features")
    labels = []
    for row in rows:
        if row["camera_id"] != "1":
            continue
        labels.append(
            dict(
                image_id=row["image_id"],
                region_version_id="region-1",
                camera_id="1",
                split="evaluation",
                adjudicated=True,
                quality_label="usable" if row["eligible_spatial"] else "invalid",
                car_count=1 if row["eligible_spatial"] else None,
                motorcycle_count=0,
                bus_count=0,
                truck_count=0,
                vehicle_count=1 if row["eligible_spatial"] else None,
            )
        )
    path = work / "test_labels.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(labels[0]))
        writer.writeheader()
        writer.writerows(labels)
    config.validation.labels = str(path)
    config.validation.minimum_evaluation_images = 1
    config.validation.maximum_mae = 0
    config.validation.maximum_absolute_bias = 0
    config.validation.maximum_false_acceptance = 0
    config.validation.maximum_false_rejection = 0
    config.validation.scope = ["1"]
    from bkk_cctv.validation import validate_release

    report = validate_release(config, work, run)
    assert report["empirical"]["status"] == "passed"
    assert report["empirical"]["count_metrics"]["vehicle"]["mae"] == 0

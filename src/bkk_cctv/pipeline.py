"""Single-writer stage coordination and local immutable release publication."""

from __future__ import annotations

import importlib.metadata
import shutil
import time
import uuid
from pathlib import Path

from .config import PipelineConfig, digest, file_hash, load_config
from .detector import run_inference
from .features import materialize_features
from .inventory import inventory_sources
from .quality import assess_quality
from .regions import load_regions
from .storage import atomic_json, event, now, read_json, write_table
from .validation import validate_release


def begin_run(config_path: Path) -> tuple[PipelineConfig, Path, str]:
    config = load_config(config_path)
    run_id = now().replace(":", "").replace("+0000", "Z")[:22] + "-" + uuid.uuid4().hex[:6]
    work = config.path("data/work") / run_id
    work.mkdir(parents=True)
    snapshot = work / "config"
    snapshot.mkdir()
    for name, path in [
        ("regions.json", config.path(config.regions)),
        ("reviews.jsonl", config.path(config.overrides)),
    ]:
        if not path.exists():
            raise ValueError(f"Missing configuration file: {path}")
        shutil.copyfile(path, snapshot / name)
    config.regions = str(snapshot / "regions.json")
    config.overrides = str(snapshot / "reviews.jsonl")
    if config.validation.labels:
        labels = snapshot / "labels.csv"
        shutil.copyfile(config.path(config.validation.labels), labels)
        config.validation.labels = str(labels)
    if config.validation.split_manifest:
        split = snapshot / "split_manifest.json"
        shutil.copyfile(config.path(config.validation.split_manifest), split)
        config.validation.split_manifest = str(split)
    payload = config.model_dump()
    atomic_json(work / "config.json", payload)
    dependencies = {
        str(config.path(config.source.archive)): file_hash(config.path(config.source.archive)),
        str(config.path(config.source.metadata)): file_hash(config.path(config.source.metadata)),
    }
    # Snapshot the small preprocessing/model definitions as well as pinning their hashes.
    for name in config.detector.auxiliary_sha256:
        source = config.path(config.detector.weights).parent / name
        if Path(name).name != name:
            raise ValueError("Model auxiliary filename must be a basename")
        shutil.copyfile(source, snapshot / ("model-" + name))
    atomic_json(
        work / "run.json",
        dict(
            run_id=run_id,
            state="working",
            created_at=now(),
            config_hash=digest(payload),
            input_hashes=dependencies,
            frozen_hashes={str(p): file_hash(p) for p in snapshot.iterdir() if p.is_file()},
            environment_lock_sha256=file_hash(config.path("uv.lock"))
            if config.path("uv.lock").exists()
            else None,
            source_code_hashes={
                str(p.relative_to(Path(__file__).parent)): file_hash(p)
                for p in Path(__file__).parent.glob("*")
                if p.is_file()
            },
            completed_stages=[],
            environment={
                name: importlib.metadata.version(name)
                for name in ["torch", "ultralytics", "duckdb", "pyarrow", "pandas", "Pillow"]
            },
        ),
    )
    return config, work, run_id


def open_run(project_root: Path, run_id: str) -> tuple[PipelineConfig, Path, str]:
    work = project_root / "data/work" / run_id
    raw = read_json(work / "config.json")
    config = PipelineConfig.model_validate(raw)
    record = read_json(work / "run.json")
    if record["config_hash"] != digest(raw):
        raise ValueError("Frozen run configuration changed")
    for name, sha in record.get("frozen_hashes", {}).items():
        if file_hash(Path(name)) != sha:
            raise ValueError("Frozen run region/review/label snapshot changed")
    return config, work, run_id


def execute_stage(stage: str, config: PipelineConfig, work: Path, run_id: str, detector=None):
    record = read_json(work / "run.json")
    if record["state"] != "working":
        raise ValueError("Cannot mutate a published run")
    for name, sha in record.get("frozen_hashes", {}).items():
        if file_hash(Path(name)) != sha:
            raise ValueError("Frozen configuration snapshot changed")
    stages = ["inventory", "quality", "infer", "features", "validate"]
    position = stages.index(stage)
    for previous in stages[:position]:
        if previous not in record["completed_stages"]:
            raise ValueError(f"Stage prerequisite missing: {previous}")
    # Changing inputs under a resumed run is a contract failure, not a cache miss.
    if stage == "inventory":
        for name, sha in record["input_hashes"].items():
            if file_hash(Path(name)) != sha:
                raise ValueError("Source input changed during run")
    regions = load_regions(config.path(config.regions))
    start = time.perf_counter()
    event(work, stage, status="started")
    if stage == "inventory":
        inventory_sources(config, work, run_id)
    elif stage == "quality":
        write_table(work, "camera_regions", regions, run_id)
        assess_quality(config, work, run_id, regions)
    elif stage == "infer":
        run_inference(config, work, run_id, regions, detector)
    elif stage == "features":
        materialize_features(config, work, run_id, regions)
    elif stage == "validate":
        report = validate_release(config, work, run_id)
        if not report["structural_pass"]:
            raise ValueError(f"Structural validation failed: {report['errors']}")
    # Re-executing an earlier stage invalidates all downstream completion markers.
    record["completed_stages"] = [s for s in record["completed_stages"] if stages.index(s) < position] + [
        stage
    ]
    record.setdefault("timings", {})[stage] = time.perf_counter() - start
    products = {
        "inventory": [
            "tables/cameras.parquet",
            "tables/images.parquet",
            "tables/observations.parquet",
            "inventory_summary.json",
        ],
        "quality": [
            "tables/camera_regions.parquet",
            "tables/quality_results.parquet",
            "quality_summary.json",
        ],
        "infer": ["tables/detections.parquet", "tables/inference_results.parquet", "inference_summary.json"],
        "features": ["tables/traffic_features.parquet"],
        "validate": ["validation_report.json"],
    }
    record.setdefault("stage_artifacts", {})[stage] = {
        name: file_hash(work / name) for name in products[stage]
    }
    atomic_json(work / "run.json", record)
    event(work, stage, status="completed", elapsed_seconds=record["timings"][stage])


def publish_release(config: PipelineConfig, work: Path, run_id: str) -> Path:
    report = validate_release(config, work, run_id)
    if not report.get("publishable"):
        raise ValueError("Publication blocked by validation gates")
    record = read_json(work / "run.json")
    if "validate" not in record["completed_stages"]:
        raise ValueError("Run has not completed validation stage")
    inventory = read_json(work / "inventory_summary.json")
    root = config.path("data/releases")
    root.mkdir(parents=True, exist_ok=True)
    release = root / run_id
    if release.exists():
        raise ValueError("Release already exists; immutable output cannot be overwritten")
    candidate = root / (run_id + ".tmp")
    if candidate.exists():
        shutil.rmtree(candidate)
    candidate.mkdir()
    shutil.copytree(work / "tables", candidate / "tables")
    shutil.copytree(work / "config", candidate / "config")
    reports = candidate / "reports"
    reports.mkdir()
    for name in [
        "inventory_summary.json",
        "quality_summary.json",
        "inference_summary.json",
        "validation_report.json",
        "archive_manifest.json",
        "events.jsonl",
    ]:
        if (work / name).exists():
            shutil.copyfile(work / name, reports / name)
    manifest = dict(
        schema_version=1,
        run_id=run_id,
        release_id=run_id,
        state="published",
        created_at=now(),
        validation_status=config.validation.status,
        empirical=report["empirical"],
        tables=report["tables"],
        dataset_id=inventory["dataset_id"],
        raw_root=inventory["raw_root"],
        source_subset=inventory["source_subset"],
        config_hash=record["config_hash"],
        input_hashes=record["input_hashes"],
        environment=record["environment"],
        environment_lock_sha256=record.get("environment_lock_sha256"),
        effective_config=config.model_dump(),
        source_code_hashes=record.get("source_code_hashes", {}),
        timings=record.get("timings", {}),
        limitations=[
            "Snapshot presence counts, not throughput or speed.",
            "Unlabeled detector and heuristic quality performance remain provisional.",
        ]
        if config.validation.status != "validated"
        else ["Validation applies only to the recorded scope."],
    )
    atomic_json(candidate / "manifest.json", manifest)
    candidate.rename(release)
    # The pointer is the only mutable part of the published dataset.
    atomic_json(config.path("data/current_release.json"), dict(release_path="releases/" + run_id))
    record["state"] = "published"
    record["release_path"] = str(release)
    atomic_json(work / "run.json", record)
    return release


def run_all(config_path: Path | None, project_root: Path, resume: str | None = None, detector=None) -> Path:
    config, work, run_id = open_run(project_root, resume) if resume else begin_run(config_path)
    print(f"Run: {run_id}", flush=True)
    for stage in ["inventory", "quality", "infer", "features", "validate"]:
        record = read_json(work / "run.json")
        for name, sha in record.get("stage_artifacts", {}).get(stage, {}).items():
            if not (work / name).exists() or file_hash(work / name) != sha:
                record["completed_stages"] = [s for s in record["completed_stages"] if s != stage]
                atomic_json(work / "run.json", record)
                break
        if stage not in record["completed_stages"]:
            execute_stage(stage, config, work, run_id, detector)
    return publish_release(config, work, run_id)

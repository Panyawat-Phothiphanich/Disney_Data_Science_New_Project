"""Structural validation and separately gated empirical count evaluation."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .config import PipelineConfig, file_hash
from .storage import SCHEMAS, atomic_json, now, read_json


def validate_release(config: PipelineConfig, work: Path, run_id: str) -> dict:
    con = duckdb.connect(":memory:")
    errors = []
    tables = {}
    for name in SCHEMAS:
        path = work / "tables" / f"{name}.parquet"
        if not path.exists():
            errors.append(dict(check="missing_table", table=name))
            continue
        import pyarrow.parquet as pq

        actual = pq.read_schema(path)
        if actual != SCHEMAS[name]:
            errors.append(dict(check="schema", table=name))
        con.read_parquet(str(path)).create_view(name)
        tables[name] = dict(
            path=f"tables/{name}.parquet",
            sha256=file_hash(path),
            rows=con.execute(f"SELECT count(*) FROM {name}").fetchall()[0][0],
        )
    if errors:
        con.close()
        report = dict(structural_pass=False, errors=errors, empirical={"status": "not_evaluated"})
        atomic_json(work / "validation_report.json", report)
        return report

    def check(name, sql, args=None):
        count = con.execute(sql, args or []).fetchall()[0][0]
        if count:
            errors.append(dict(check=name, violations=int(count)))

    keys = dict(
        cameras="camera_id",
        images="image_id",
        observations="observation_id",
        camera_regions="region_version_id",
        quality_results="image_id",
        inference_results="image_id",
        detections="inference_key,detection_index",
        traffic_features="observation_id,roi_id",
    )
    for name, key in keys.items():
        check(
            f"{name}_unique",
            f"SELECT count(*) FROM (SELECT {key},count(*) n FROM {name} GROUP BY {key} HAVING n<>1)",
        )
        check(
            f"{name}_run",
            f"SELECT count(*) FROM {name} WHERE run_id IS DISTINCT FROM ? OR schema_version IS DISTINCT FROM 1",
            [run_id],
        )
    checks = {
        "image_membership": "SELECT count(*) FROM images i LEFT JOIN observations o USING(observation_id) WHERE o.observation_id IS NULL",
        "selected_member": """SELECT count(*) FROM observations o LEFT JOIN images i ON o.selected_image_id=i.image_id
                             WHERE o.selected_image_id IS NOT NULL AND (i.image_id IS NULL OR i.observation_id<>o.observation_id)""",
        "member_count": """SELECT count(*) FROM observations o LEFT JOIN
                          (SELECT observation_id,count(*) n FROM images GROUP BY observation_id) i USING(observation_id)
                          WHERE o.member_count IS DISTINCT FROM i.n""",
        "conflict_selection": "SELECT count(*) FROM observations WHERE identity_status='conflict' AND selected_image_id IS NOT NULL",
        "quality_accounting": "SELECT count(*) FROM images i LEFT JOIN quality_results q USING(image_id) WHERE q.image_id IS NULL",
        "inference_accounting": "SELECT count(*) FROM images i LEFT JOIN inference_results r USING(image_id) WHERE r.image_id IS NULL",
        "feature_reference": """SELECT count(*) FROM traffic_features f LEFT JOIN observations o USING(observation_id)
                                WHERE o.observation_id IS NULL""",
        "region_reference": """SELECT count(*) FROM camera_regions r LEFT JOIN images i ON r.reference_image_id=i.image_id
             WHERE i.image_id IS NULL OR r.camera_id IS DISTINCT FROM i.camera_id
             OR r.reference_width_px IS DISTINCT FROM i.width_px OR r.reference_height_px IS DISTINCT FROM i.height_px""",
        "negative_counts": """SELECT count(*) FROM traffic_features WHERE car_count<0 OR motorcycle_count<0
                               OR bus_count<0 OR truck_count<0 OR vehicle_count<0""",
        "count_null_contract": """SELECT count(*) FROM traffic_features WHERE
            (eligible_spatial AND (car_count IS NULL OR motorcycle_count IS NULL OR bus_count IS NULL OR truck_count IS NULL
             OR vehicle_count IS DISTINCT FROM car_count+motorcycle_count+bus_count+truck_count)) OR
            (NOT eligible_spatial AND (car_count IS NOT NULL OR motorcycle_count IS NOT NULL OR bus_count IS NOT NULL
             OR truck_count IS NOT NULL OR vehicle_count IS NOT NULL))""",
        "temporal_gates": """SELECT count(*) FROM traffic_features f JOIN observations o USING(observation_id)
             WHERE eligible_temporal AND (NOT eligible_spatial OR o.timestamp_status<>'verified' OR f.observed_at_utc IS NULL)""",
        "spatial_gates": """SELECT count(*) FROM traffic_features f
             LEFT JOIN observations o USING(observation_id) LEFT JOIN cameras c ON f.camera_id=c.camera_id
             LEFT JOIN quality_results q ON f.image_id=q.image_id LEFT JOIN inference_results i ON f.image_id=i.image_id
             LEFT JOIN camera_regions r ON f.region_version_id=r.region_version_id
             WHERE eligible_spatial AND (c.camera_id IS NULL OR o.identity_status IS DISTINCT FROM 'verified'
              OR q.quality_status IS DISTINCT FROM 'usable' OR i.status IS DISTINCT FROM 'success'
              OR r.review_status IS DISTINCT FROM 'approved' OR r.region_version_id IS NULL OR i.max_det_reached)""",
        "coordinate_bounds": """SELECT count(*) FROM detections d JOIN inference_results i USING(inference_key)
             JOIN images m USING(image_id) WHERE d.confidence NOT BETWEEN 0 AND 1
             OR NOT isfinite(d.confidence) OR NOT isfinite(d.x1) OR NOT isfinite(d.x2) OR NOT isfinite(d.y1) OR NOT isfinite(d.y2)
             OR d.x1<0 OR d.y1<0 OR d.x2>m.width_px+.01 OR d.y2>m.height_px+.01 OR d.x2<=d.x1 OR d.y2<=d.y1""",
        "success_detection_accounting": """SELECT count(*) FROM inference_results i LEFT JOIN
             (SELECT inference_key,count(*) n FROM detections GROUP BY inference_key) d USING(inference_key)
             WHERE i.status='success' AND i.retained_detection_count IS DISTINCT FROM coalesce(d.n,0)""",
        "orphan_detections": """SELECT count(*) FROM detections d WHERE NOT EXISTS
             (SELECT 1 FROM inference_results i WHERE i.inference_key=d.inference_key AND i.status='success')""",
        "coordinate_metadata": """SELECT count(*) FROM cameras WHERE latitude IS NOT NULL AND
             (NOT isfinite(latitude) OR latitude NOT BETWEEN -90 AND 90) OR longitude IS NOT NULL AND
             (NOT isfinite(longitude) OR longitude NOT BETWEEN -180 AND 180)""",
    }
    for name, sql in checks.items():
        check(name, sql)
    empirical = evaluate_labels(config, con)
    con.close()
    structural_pass = not errors
    publishable = structural_pass and (
        config.validation.status != "validated" or empirical["status"] == "passed"
    )
    report = dict(
        at=now(),
        structural_pass=structural_pass,
        publishable=publishable,
        errors=errors,
        empirical=empirical,
        tables=tables,
        release_status=config.validation.status,
    )
    atomic_json(work / "validation_report.json", report)
    return report


def evaluate_labels(config: PipelineConfig, con) -> dict:
    policy = config.validation
    if not policy.labels:
        return dict(status="not_evaluated", reason="No adjudicated evaluation labels supplied")
    labels = pd.read_csv(
        config.path(policy.labels), dtype={"image_id": str, "region_version_id": str, "camera_id": str}
    )
    required = {"image_id", "region_version_id", "quality_label", "split", "adjudicated"}
    if not required.issubset(labels.columns):
        raise ValueError(f"Missing label columns: {required - set(labels.columns)}")
    if policy.split_manifest:
        assignment = {r["image_id"]: r for r in read_json(config.path(policy.split_manifest))["samples"]}
        for row in labels.to_dict("records"):
            if row["image_id"] not in assignment or row["split"] != assignment[row["image_id"]]["split"]:
                raise ValueError("Manual label split differs from frozen sampling manifest")
    labels = labels[
        (labels["split"] == "evaluation") & labels["adjudicated"].astype(str).str.lower().isin(["true", "1"])
    ]
    if labels.duplicated(["image_id", "region_version_id"]).any():
        raise ValueError("Duplicate evaluation labels")
    if not labels["quality_label"].isin(["usable", "invalid", "review"]).all():
        raise ValueError("Adjudicated labels must have an explicit quality label")
    usable_labels = labels["quality_label"].eq("usable")
    for name in ["car_count", "motorcycle_count", "bus_count", "truck_count", "vehicle_count"]:
        if name not in labels:
            raise ValueError(f"Missing manual count column: {name}")
        values = pd.to_numeric(labels.loc[usable_labels, name], errors="raise")
        if values.isna().any() or (values < 0).any() or (values % 1 != 0).any():
            raise ValueError("Usable manual count labels must be nonnegative integers")
    if "group_id" in labels:
        all_labels = pd.read_csv(config.path(policy.labels))
        if all_labels.groupby("group_id").split.nunique().gt(1).any():
            raise ValueError("Label group crosses development/evaluation splits")
    predicted = con.execute(
        "SELECT f.*,q.quality_status effective_quality FROM traffic_features f LEFT JOIN quality_results q USING(image_id)"
    ).fetchdf()
    joined = labels.merge(
        predicted,
        on=["image_id", "region_version_id"],
        how="left",
        suffixes=("_true", "_pred"),
        validate="one_to_one",
    )
    if policy.scope:
        column = "camera_id_pred" if "camera_id_pred" in joined else "camera_id"
        joined = joined[joined[column].isin(policy.scope)]
    usable = joined["quality_label"] == "usable"
    invalid = joined["quality_label"] == "invalid"
    accepted = joined["effective_quality"].eq("usable")
    false_accept = float((invalid & accepted).sum() / invalid.sum()) if invalid.sum() else None
    false_reject = float((usable & ~accepted).sum() / usable.sum()) if usable.sum() else None
    by_class = {}
    for name in ["vehicle", "car", "motorcycle", "bus", "truck"]:
        truth = name + "_count_true"
        pred = name + "_count_pred"
        if truth not in joined or pred not in joined:
            continue
        subset = joined[usable & joined[truth].notna() & joined[pred].notna()]
        if subset.empty:
            continue
        error = subset[pred].astype(float) - subset[truth].astype(float)
        by_class[name] = dict(
            n=len(error),
            mae=float(error.abs().mean()),
            bias=float(error.mean()),
            absolute_error_p90=float(np.percentile(error.abs(), 90)),
        )
    breakdowns = {}
    if {"vehicle_count_true", "vehicle_count_pred"}.issubset(joined.columns):
        measured = joined[
            usable & joined.vehicle_count_true.notna() & joined.vehicle_count_pred.notna()
        ].copy()
        measured["error"] = measured.vehicle_count_pred.astype(float) - measured.vehicle_count_true.astype(
            float
        )
        for field in ["camera_id_pred" if "camera_id_pred" in measured else "camera_id", "lighting"]:
            if field not in measured:
                continue
            breakdowns[field] = {
                str(key): dict(
                    n=len(group), mae=float(group.error.abs().mean()), bias=float(group.error.mean())
                )
                for key, group in measured.groupby(field, dropna=False)
            }
    total = by_class.get("vehicle", {})
    gates = dict(
        sample_size=total.get("n", 0) >= policy.minimum_evaluation_images,
        mae=policy.maximum_mae is not None and total.get("mae", float("inf")) <= policy.maximum_mae,
        bias=policy.maximum_absolute_bias is not None
        and abs(total.get("bias", float("inf"))) <= policy.maximum_absolute_bias,
        false_acceptance=policy.maximum_false_acceptance is not None
        and false_accept is not None
        and false_accept <= policy.maximum_false_acceptance,
        false_rejection=policy.maximum_false_rejection is not None
        and false_reject is not None
        and false_reject <= policy.maximum_false_rejection,
        explicit_scope=bool(policy.scope),
        frozen_split=bool(policy.split_manifest) if policy.status == "validated" else True,
    )
    return dict(
        status="passed" if all(gates.values()) else "insufficient_or_failed",
        gates=gates,
        labeled_images=len(joined),
        usable_labels=int(usable.sum()),
        invalid_labels=int(invalid.sum()),
        count_metrics=by_class,
        breakdowns=breakdowns,
        false_acceptance=false_accept,
        false_rejection=false_reject,
        scope=policy.scope,
        labels_sha256=file_hash(config.path(policy.labels)),
    )

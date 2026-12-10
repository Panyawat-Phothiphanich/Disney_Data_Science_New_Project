"""SQL and pandas access pinned to one immutable manifest-selected release."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import pandas as pd

from .config import file_hash
from .storage import SCHEMAS, read_json


def resolve_release(path: Path) -> Path:
    path = path.resolve()
    if path.is_file():
        pointer = read_json(path)
        return (path.parent / pointer["release_path"]).resolve()
    return path


def connect_release(path: Path, verify_checksums: bool = True):
    release = resolve_release(path)
    manifest = read_json(release / "manifest.json")
    if manifest["schema_version"] != 1 or manifest["state"] != "published":
        raise ValueError("Unsupported or unpublished release")
    con = duckdb.connect(":memory:")
    try:
        for name in SCHEMAS:
            entry = manifest["tables"][name]
            file = release / entry["path"]
            if not file.resolve().is_relative_to(release):
                raise ValueError("Table path escapes release")
            if verify_checksums and file_hash(file) != entry["sha256"]:
                raise ValueError(f"Release checksum mismatch: {name}")
            con.read_parquet(str(file)).create_view(name)
            bad = con.execute(
                f"SELECT count(*) FROM {name} WHERE run_id IS DISTINCT FROM ? OR schema_version IS DISTINCT FROM 1",
                [manifest["run_id"]],
            ).fetchall()[0][0]
            if bad:
                raise ValueError("Mixed run IDs or schema versions")
        register_views(con)
    except Exception:
        con.close()
        raise
    return con


def register_views(con):
    con.execute("""CREATE VIEW v_observations_audit AS
        SELECT o.*, coalesce(q.quality_status,'review') AS quality_status, i.status AS processing_status,
               greatest(o.member_count-1,0) AS n_alias_files,
               CASE WHEN o.identity_status <> 'verified' THEN 'blocked_other'
                    WHEN q.quality_status='invalid' THEN 'invalid'
                    WHEN q.quality_status='review' OR q.quality_status IS NULL THEN 'review'
                    WHEN i.status='failed' THEN 'failed'
                    WHEN EXISTS(SELECT 1 FROM traffic_features f WHERE f.observation_id=o.observation_id
                                AND f.eligible_temporal) THEN 'valid'
                    ELSE 'blocked_other' END AS outcome
        FROM observations o LEFT JOIN quality_results q ON o.selected_image_id=q.image_id
        LEFT JOIN inference_results i ON o.selected_image_id=i.image_id""")
    con.execute("""CREATE VIEW v_traffic_observations AS
        SELECT f.*, c.location_th_raw, c.location_en_raw, c.latitude, c.longitude,
               f.observed_at_utc AT TIME ZONE 'Asia/Bangkok' AS observed_at_local,
               q.quality_flags, i.status AS processing_status
        FROM traffic_features f LEFT JOIN cameras c USING(camera_id)
        LEFT JOIN quality_results q ON f.image_id=q.image_id
        LEFT JOIN inference_results i ON f.image_id=i.image_id""")
    con.execute(
        "CREATE VIEW v_traffic_temporal AS SELECT * FROM v_traffic_observations WHERE eligible_temporal"
    )
    con.execute("""CREATE VIEW v_hourly_traffic AS
        WITH stats AS (
            SELECT f.camera_id,roi_id,camera_view_id,region_version_id,
                date_trunc('hour',f.observed_at_utc AT TIME ZONE 'Asia/Bangkok') AS hour_local,
                count(*) AS n_acquisitions,
                sum(CASE WHEN o.identity_status='conflict' THEN 0 ELSE greatest(o.member_count-1,0) END) AS n_alias_files,
                count(*) FILTER(WHERE eligible_temporal) AS n_valid,
                count(*) FILTER(WHERE feature_status='blocked_quality' AND quality_status='invalid') AS n_invalid,
                count(*) FILTER(WHERE feature_status='blocked_quality' AND quality_status<>'invalid') AS n_review,
                count(*) FILTER(WHERE feature_status='failed_inference') AS n_failed,
                count(*) FILTER(WHERE feature_status IN ('blocked_identity','blocked_region','blocked_time')) AS n_blocked_other,
                avg(vehicle_count) FILTER(WHERE eligible_temporal) AS mean_visible_vehicles,
                median(vehicle_count) FILTER(WHERE eligible_temporal) AS median_visible_vehicles
            FROM traffic_features f JOIN observations o USING(observation_id)
            WHERE f.observed_at_utc IS NOT NULL AND o.timestamp_status='verified'
            GROUP BY f.camera_id,roi_id,camera_view_id,region_version_id,hour_local
        ) SELECT *,
                 n_valid::DOUBLE/nullif(n_acquisitions,0) AS valid_fraction,
                 NULL::DOUBLE AS scheduled_coverage
          FROM stats""")


def load_traffic(
    release_path: Path,
    camera_ids: list[str] | None = None,
    start_utc: datetime | None = None,
    end_utc: datetime | None = None,
    roi_id: str = "road_total",
    accepted_only: bool = True,
) -> pd.DataFrame:
    clauses = ["roi_id = ?"]
    args = [roi_id]
    if accepted_only:
        clauses.append("eligible_temporal")
    if camera_ids:
        clauses.append("camera_id IN (" + ",".join("?" for _ in camera_ids) + ")")
        args.extend(camera_ids)
    for column, value in [(">=", start_utc), ("<", end_utc)]:
        if value is not None:
            if value.tzinfo is None:
                raise ValueError("Query timestamps must be timezone-aware")
            clauses.append("observed_at_utc " + column + " ?")
            args.append(value)
    con = connect_release(release_path)
    try:
        df = con.execute(
            "SELECT * FROM v_traffic_observations WHERE "
            + " AND ".join(clauses)
            + " ORDER BY camera_id,observed_at_utc",
            args,
        ).fetchdf()
    finally:
        con.close()
    for name in ["car_count", "motorcycle_count", "bus_count", "truck_count", "vehicle_count"]:
        df[name] = df[name].astype("Int32")
    return df

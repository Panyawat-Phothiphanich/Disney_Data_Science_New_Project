"""Join a small, explicitly curated Wikidata gazetteer; never imply citywide coverage."""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path

import pandas as pd

from bkk_cctv.config import file_hash
from bkk_cctv.query import load_traffic, resolve_release
from bkk_cctv.storage import atomic_json, now, read_json, read_table

LICENSE_URL = "https://www.wikidata.org/wiki/Wikidata:Licensing"
LIMITATIONS = [
    "Eleven curated places, including four schools; not an exhaustive school or landmark inventory.",
    "Nearest means nearest in this curated list. Missing links do not imply no nearby schools.",
    "Retrieved current Wikidata revisions, not a historical August 2026 location snapshot.",
    "Straight-line point distances use supplied camera coordinates and place representative points, not school gates or road routes.",
    "Coordinate precision is retained as source metadata, not a certified positional error bound. Camera coordinates are not independently verified.",
    "Location association does not establish a school effect; bell schedules, holidays and comparison sites are not yet verified.",
]


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    a = (
        math.sin(math.radians(lat2 - lat1) / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 6371008.8 * 2 * math.asin(min(1, math.sqrt(a)))


def coordinate(entity: dict) -> tuple[dict, str]:
    statements = [
        s for s in entity["claims"].get("P625", [])
        if s.get("rank") != "deprecated" and s["mainsnak"].get("snaktype") == "value"
        and s["mainsnak"]["datavalue"]["value"].get("globe", "").endswith("/Q2")
    ]
    preferred = [s for s in statements if s.get("rank") == "preferred"]
    candidates = preferred or statements
    if len(candidates) != 1:
        raise ValueError(f"Expected one unambiguous Earth coordinate: {entity['id']}")
    return candidates[0]["mainsnak"]["datavalue"]["value"], candidates[0]["id"]


def main() -> None:
    out = Path("reports/phase2/landmarks")
    raw = Path("data/external/wikidata")
    out.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    registry = read_json(Path("configs/landmarks.json"))
    places, provenance = [], []
    for item in registry:
        qid = item["qid"]
        path = raw / f"{qid}.json"
        url = f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json"
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "BangkokCCTVAcademicResearch/0.1"})
            with urllib.request.urlopen(request, timeout=30) as response:
                path.write_bytes(response.read())
        entity = read_json(path)["entities"][qid]
        point, statement_id = coordinate(entity)
        place = dict(
            **item, source_label=entity["labels"].get("en", entity["labels"].get("th", {})).get("value"),
            latitude=point["latitude"], longitude=point["longitude"],
            coordinate_precision_degrees=point.get("precision"),
            coordinate_precision_review_required=(point.get("precision") or 0) >= 0.001,
            source_url=f"https://www.wikidata.org/wiki/{qid}",
            revision_id=entity["lastrevid"], coordinate_statement_id=statement_id,
            source_sha256=file_hash(path), attribution="Wikidata contributors; CC0",
        )
        places.append(place)
        provenance.append(dict(qid=qid, url=url, lastrevid=entity["lastrevid"], sha256=file_hash(path)))
    # Reuse the captured JSON bytes; never silently refresh source revisions on a rerun.
    if not (out / "source.json").exists():
        atomic_json(out / "source.json", dict(
            recorded_at=now(), source="Wikidata entity JSON", license="CC0", license_url=LICENSE_URL,
            registry_sha256=file_hash(Path("configs/landmarks.json")), entities=provenance,
            limitations=LIMITATIONS,
        ))
    saved_source = read_json(out / "source.json")
    if saved_source["entities"] != provenance or saved_source["registry_sha256"] != file_hash(Path("configs/landmarks.json")):
        raise ValueError("Frozen place source changed; use a new output version")

    release = resolve_release(Path("data/current_release.json"))
    cameras = read_table(release, "cameras")
    rows, links = [], []
    for camera in cameras:
        lat, lon = camera["latitude"], camera["longitude"]
        row = dict(camera_id=camera["camera_id"], camera_name=camera["location_en_raw"],
                   camera_latitude=lat, camera_longitude=lon,
                   geolocation_review_required=camera["camera_id"] in {"529", "1039", "1589"},
                   context_scope="curated_11_places_only", context_license="Wikidata CC0")
        distances = [] if lat is None or lon is None else sorted(
            [(distance_m(lat, lon, p["latitude"], p["longitude"]), p) for p in places], key=lambda x: x[0]
        )
        for category in ["school", "landmark"]:
            subset = [(d, p) for d, p in distances if (p["category"] == "school") == (category == "school")]
            prefix = f"nearest_curated_{category}"
            if subset:
                d, p = subset[0]
                row.update({prefix + "_name": p["name"], prefix + "_distance_m": round(d, 1),
                            prefix + "_qid": p["qid"], prefix + "_source_url": p["source_url"],
                            prefix + "_coordinate_precision_degrees": p["coordinate_precision_degrees"],
                            prefix + "_coordinate_review_required": p["coordinate_precision_review_required"]})
            else:
                row.update({prefix + s: None for s in ["_name", "_distance_m", "_qid", "_source_url",
                            "_coordinate_precision_degrees", "_coordinate_review_required"]})
        # Candidate radius links are exploratory; no absence/negative school label is generated.
        links.extend(dict(camera_id=camera["camera_id"], point_distance_m=round(d, 1), **p)
                     for d, p in distances if d <= 1000)
        rows.append(row)
    context = pd.DataFrame(rows)
    context.to_csv(out / "camera_context.csv", index=False)
    context.to_parquet(out / "camera_context.parquet", index=False)
    pd.DataFrame(places).to_csv(out / "places.csv", index=False)
    pd.DataFrame(links).to_csv(out / "camera_place_links.csv", index=False)
    traffic = load_traffic(release)
    joined = traffic.merge(context, on="camera_id", how="left", validate="many_to_one")
    assert len(joined) == len(traffic) and joined.context_scope.notna().all()
    original = {"1060", "112", "136", "137", "139", "150", "196", "239", "395", "432"}
    joined["camera_coverage_scope"] = joined.camera_id.map(
        lambda c: "original_reviewed_week" if c in original else "explicit_reviewed_samples_only")
    joined["human_validated"] = False
    joined["measurement_review_note"] = pd.Series(pd.NA, index=joined.index, dtype="string")
    # Preserve a discovered counterexample instead of discarding it or changing the frozen audit.
    suspect = joined[joined.image_id == "735733813ada5aa78836c8f91bf0cd62d140d0105a06e5e571786778585b8a33"]
    if not suspect.empty:
        joined.loc[suspect.index, "measurement_review_note"] = (
            "AI visual review: motorcycles visible at night despite zero detector count; suspected undercount, requires human review")
        row = suspect.iloc[0]
        atomic_json(out.parent / "measurement_review.json", dict(
            reviewer="Codex AI", human_verified=False, source_release=release.name,
            observations=[dict(camera_id="938", image_id=row.image_id, observed_at_local=str(row.observed_at_local),
                               predicted_count=int(row.vehicle_count), exact_reference_count=None,
                               finding="Visible motorcycles in a reviewed night preview; original frozen YOLO26x output was zero",
                               evidence=f"../{release.name}/detections/camera-938.jpg")],
            action="Preserve model output and flag it; do not treat zero as verified absence or omit the case to improve metrics"))
    joined.to_parquet(out.parent / "traffic_with_context.parquet", index=False)
    joined.to_csv(out.parent / "traffic_with_context.csv", index=False, encoding="utf-8-sig")
    atomic_json(out / "summary.json", dict(
        source_release=release.name, cameras=len(context), curated_places=len(places),
        curated_schools=sum(p["category"] == "school" for p in places),
        candidate_point_links_within_1km=len(links), counted_observations=len(joined),
        counted_cameras=joined.camera_id.nunique(), source_manifest_sha256=file_hash(out / "source.json"),
        status="provisional_curated_context", limitations=LIMITATIONS,
    ))
    print(f"Joined {len(joined):,} counted snapshots with context for {len(context)} cameras; {len(places)} curated places.")


if __name__ == "__main__":
    main()

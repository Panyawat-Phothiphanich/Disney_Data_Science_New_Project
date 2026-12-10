import pytest

from bkk_cctv.config import file_hash, load_config
from bkk_cctv.detector import inference_key, suppress_vehicle_duplicates, verify_model


def box(index, label, score, coords):
    return dict(
        detection_index=index,
        mapped_class=label,
        confidence=score,
        **dict(zip(("x1", "y1", "x2", "y2"), coords)),
    )


def test_cross_class_suppression_keeps_strongest_and_adjacent_vehicle():
    rows = [
        box(0, "truck", 0.4, (0, 0, 100, 100)),
        box(1, "car", 0.9, (1, 1, 99, 99)),
        box(2, "car", 0.8, (95, 0, 195, 100)),
        box(3, "car", 0.6, (300, 0, 300, 100)),
    ]
    kept = suppress_vehicle_duplicates(rows, 0.5, 100)
    assert [(r["mapped_class"], r["confidence"]) for r in kept] == [("car", 0.9), ("car", 0.8)]
    assert [r["detection_index"] for r in kept] == [0, 1]


def test_class_agnostic_policy_and_backend_invalidate_cache(sample_project, monkeypatch):
    c = load_config(sample_project)
    image = {"content_sha256": "test-content"}
    first = inference_key(image, c)
    c.detector.agnostic_nms = True
    second = inference_key(image, c)
    assert second != first
    # Optional D-FINE packages are not needed to test cache-key dependencies.
    import importlib.metadata

    installed_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "test-version" if name in {"transformers", "safetensors"} else installed_version(name),
    )
    c.detector.backend = "dfine"
    assert inference_key(image, c) != second
    c.detector.auxiliary_sha256 = {"config.json": "changed"}
    assert inference_key(image, c) != second


def test_auxiliary_checkpoint_tampering_is_rejected(sample_project):
    c = load_config(sample_project)
    folder = c.path(c.detector.weights).parent
    checkpoint = folder / "model.safetensors"
    checkpoint.write_bytes(b"fake weights used only for checksum test")
    c.detector.backend = "dfine"
    c.detector.weights = str(checkpoint)
    c.detector.weights_sha256 = file_hash(checkpoint)
    for name in ["config.json", "preprocessor_config.json"]:
        (folder / name).write_text("{}")
    c.detector.auxiliary_sha256 = {
        name: file_hash(folder / name) for name in ["config.json", "preprocessor_config.json"]
    }
    assert verify_model(c) == checkpoint
    (folder / "preprocessor_config.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="auxiliary"):
        verify_model(c)
    c.detector.auxiliary_sha256 = {}
    with pytest.raises(ValueError, match="pinned"):
        verify_model(c)


def test_auxiliary_path_cannot_escape_checkpoint_directory(sample_project):
    c = load_config(sample_project)
    c.detector.auxiliary_sha256 = {"../other.json": "anything"}
    with pytest.raises(ValueError, match="auxiliary"):
        verify_model(c)

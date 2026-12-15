"""Verify local event persistence and numerical array archives."""

import json
import logging
import os
from pathlib import Path
from unittest.mock import MagicMock, patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

import goggles as gg
from goggles._core.integrations.storage import LocalStorageHandler


def _capture_logger_messages(
    logger: logging.Logger,
) -> tuple[list[str], logging.Handler]:
    messages: list[str] = []

    class _MessageCollector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    collector = _MessageCollector()
    logger.addHandler(collector)
    return messages, collector


@pytest.fixture
def tmp_handler(tmp_path):
    handler = LocalStorageHandler(tmp_path)
    handler.open()
    yield handler
    handler.close()


def make_event(kind, payload=None, extra=None, *, scope="global", step=None):
    event = MagicMock()
    event.scope = scope
    event.step = step
    event_data = {
        "kind": kind,
        "scope": scope,
        "step": step,
        "payload": payload,
        "extra": {},  # Keep top-level empty for typing compatibility if needed
    }
    if extra:
        for k, v in extra.items():
            event_data[f"extra.{k}"] = v

    event.to_dict.return_value = event_data
    return event


# -------------------------------------------------------------------------
# Initialization and structure
# -------------------------------------------------------------------------


def test_open_creates_directories(tmp_path):
    handler = LocalStorageHandler(tmp_path)
    handler.open()
    for sub in [
        "images",
        "videos",
        "artifacts",
        "vector_fields",
        "trajectories",
        "histograms",
    ]:
        assert (tmp_path / sub).exists(), (
            f"Sub-directory '{sub}' should be created on open"
        )
    assert (tmp_path / "log.jsonl").exists(), (
        "log.jsonl should be created on open"
    )


def test_to_dict_and_from_dict_roundtrip(tmp_path):
    handler = LocalStorageHandler(tmp_path, name="test_jsonl")
    data = handler.to_dict()
    rebuilt = LocalStorageHandler.from_dict(data)
    assert rebuilt.name == handler.name, "Rebuilt handler name mismatch"
    assert rebuilt._base_path == handler._base_path, (
        "Rebuilt handler base path mismatch"
    )


# -------------------------------------------------------------------------
# Media serialization helpers
# -------------------------------------------------------------------------


def test_json_serializer_numpy_types(tmp_handler):
    arr = np.array([1, 2, 3])
    assert tmp_handler._json_serializer(arr) == [
        1,
        2,
        3,
    ], "JSON serializer should convert numpy arrays to lists"
    assert isinstance(tmp_handler._json_serializer(np.int64(5)), int), (
        "JSON serializer should convert np.int64 to int"
    )
    assert isinstance(tmp_handler._json_serializer(np.float32(1.0)), float), (
        "JSON serializer should convert np.float32 to float"
    )
    assert "object" in tmp_handler._json_serializer(object()), (
        "JSON serializer should represent unknown objects as strings "
        "containing 'object'"
    )


@patch("goggles._core.integrations.storage.save_numpy_image")
def test_save_image_to_file_calls_helper(mock_save, tmp_handler):
    event = {
        "payload": np.zeros((4, 4, 3)),
        "extra.format": "png",
        "extra.name": "img_name",
    }
    updated = tmp_handler._save_image_to_file(event)
    assert os.path.join("images", "img_name.png") in updated["payload"], (
        "Image payload should contain relative path to saved png"
    )
    mock_save.assert_called_once()


@patch("goggles._core.integrations.storage.save_numpy_mp4")
def test_save_video_to_file_mp4(mock_save, tmp_handler):
    event = {
        "payload": np.zeros((2, 2, 2, 3)),
        "extra.format": "mp4",
        "extra.name": "vid",
        "extra.fps": 5.0,
    }
    updated = tmp_handler._save_video_to_file(event)
    assert os.path.join("videos", "vid.mp4") in updated["payload"], (
        "Video payload should contain relative path to saved mp4"
    )
    mock_save.assert_called_once()


@patch("goggles._core.integrations.storage.save_numpy_gif")
def test_save_video_to_file_gif(mock_save, tmp_handler):
    event = {
        "payload": np.zeros((2, 2, 2, 3)),
        "extra.format": "gif",
        "extra.name": "anim",
        "extra.fps": 10.0,
        "extra.loop": 1,
    }
    updated = tmp_handler._save_video_to_file(event)
    assert os.path.join("videos", "anim.gif") in updated["payload"], (
        "Video payload should contain relative path to saved gif"
    )
    mock_save.assert_called_once()


def test_save_video_to_file_unknown_format_warns(tmp_handler):
    event = {"payload": np.zeros((2, 2)), "extra.format": "avi"}
    messages, collector = _capture_logger_messages(tmp_handler._logger)
    try:
        res = tmp_handler._save_video_to_file(event)
    finally:
        tmp_handler._logger.removeHandler(collector)
    assert res is None, "Should return None for unknown video format"
    assert any("Unknown video format" in m for m in messages), (
        "Should log a warning for unknown video format"
    )


def test_save_artifact_to_file_json(tmp_handler):
    payload = {"key": "value"}
    event = {"payload": payload, "extra.format": "json", "extra.name": "art"}
    updated = tmp_handler._save_artifact_to_file(event)
    path = tmp_handler._base_path / updated["payload"]
    assert path.exists(), f"Artifact file '{path}' should exist"
    with open(path) as f:
        data = json.load(f)
    assert data == payload, "Loaded artifact data mismatch"


def test_save_artifact_to_file_yaml(tmp_handler):
    payload = {"key": "value"}
    event = {"payload": payload, "extra.format": "yaml", "extra.name": "art2"}
    updated = tmp_handler._save_artifact_to_file(event)
    path = tmp_handler._base_path / updated["payload"]
    assert path.exists(), f"YAML artifact file '{path}' should exist"
    text = path.read_text()
    assert "key" in text, "YAML content missing expected key"


def test_save_artifact_to_file_unknown_format_warns(tmp_handler):
    event = {"payload": "data", "extra.format": "bin"}
    messages, collector = _capture_logger_messages(tmp_handler._logger)
    try:
        res = tmp_handler._save_artifact_to_file(event)
    finally:
        tmp_handler._logger.removeHandler(collector)
    assert res is None, "Should return None for unknown artifact format"
    assert any("Unknown artifact format" in m for m in messages), (
        "Should log a warning for unknown artifact format"
    )


@patch(
    "goggles._core.integrations.storage.save_numpy_vector_field_visualization"
)
def test_save_vector_field_to_file(mock_save, tmp_handler):
    event = {
        "payload": np.zeros((2, 2, 2)),
        "extra.store_visualization": True,
        "extra.mode": "magnitude",
        "extra.name": "vf",
    }
    updated = tmp_handler._save_vector_field_to_file(event)
    path = tmp_handler._base_path / updated["payload"]
    assert path.exists(), (
        f"Vector field visualization file '{path}' should exist"
    )
    mock_save.assert_called_once()


def test_save_vector_field_to_file_with_unknown_mode_warns(tmp_handler):
    event = {
        "payload": np.zeros((2, 2, 2)),
        "extra.store_visualization": True,
        "extra.mode": "unknown",
    }
    messages, collector = _capture_logger_messages(tmp_handler._logger)
    try:
        tmp_handler._save_vector_field_to_file(event)
    finally:
        tmp_handler._logger.removeHandler(collector)
    assert any(
        "Unknown vector field visualization mode" in m for m in messages
    ), "Should log a warning for unknown vector field visualization mode"


@patch(
    "goggles._core.integrations.storage.save_numpy_trajectories_visualization"
)
def test_save_trajectories_to_file_with_visualization(mock_save, tmp_handler):
    event = {
        "payload": np.random.randn(3, 10, 2),
        "extra.store_visualization": True,
        "extra.name": "traj",
    }
    updated = tmp_handler._save_trajectories_to_file(event)
    npy_path = tmp_handler._base_path / updated["payload"]
    assert npy_path.exists(), "Trajectories .npy file should exist"
    assert np.load(npy_path).shape == (3, 10, 2), (
        f"Saved trajectories shape mismatch: expected (3, 10, 2), "
        f"got {np.load(npy_path).shape}"
    )
    mock_save.assert_called_once()


def test_save_trajectories_to_file_no_visualization(tmp_handler):
    event = {
        "payload": np.random.randn(3, 10, 2),
        "extra.name": "traj",
    }
    updated = tmp_handler._save_trajectories_to_file(event)
    npy_path = tmp_handler._base_path / updated["payload"]
    assert npy_path.exists(), (
        f"Trajectories .npy file should exist at {npy_path}"
    )
    viz_dir = tmp_handler._trajectories_dir / "visualizations"
    assert not viz_dir.exists() or not any(viz_dir.iterdir()), (
        "No visualization should be written when store_visualization is absent"
    )


def test_save_histogram_to_file(tmp_handler):
    event = {"payload": np.arange(10), "extra.name": "hist"}
    updated = tmp_handler._save_histogram_to_file(event)
    path = tmp_handler._base_path / updated["payload"]
    assert np.load(path).shape == (10,), "Saved histogram shape mismatch"


# -------------------------------------------------------------------------
# Handle and can_handle
# -------------------------------------------------------------------------


def test_can_handle_recognized_and_unrecognized(tmp_handler):
    assert tmp_handler.can_handle("image"), (
        "LocalStorageHandler should handle 'image' events"
    )
    assert not tmp_handler.can_handle("nonsense"), (
        "LocalStorageHandler should not handle 'nonsense' events"
    )


def test_handle_writes_jsonl(tmp_handler):
    event = make_event("log", {"msg": "hello"})
    tmp_handler.handle(event)
    log_path = tmp_handler._base_path / "log.jsonl"
    content = log_path.read_text()
    assert '"msg": "hello"' in content, (
        "Logged message missing from log.jsonl content"
    )


@patch.object(LocalStorageHandler, "_save_image_to_file", autospec=True)
def test_handle_image_event_uses_helper(mock_save, tmp_handler):
    e = make_event("image", np.zeros((2, 2, 3)))
    tmp_handler.handle(e)
    mock_save.assert_called_once()


def test_handle_invalid_media_warns(tmp_handler):
    with patch.object(
        LocalStorageHandler, "_save_video_to_file", return_value=None
    ):
        event = make_event("video", np.zeros((2, 2, 2, 3)))
        messages, collector = _capture_logger_messages(tmp_handler._logger)
        try:
            tmp_handler.handle(event)
        finally:
            tmp_handler._logger.removeHandler(collector)
        assert any("Skipping event logging" in m for m in messages), (
            "Should log a warning when skipping event logging due to failure"
        )


# -------------------------------------------------------------------------
# Monotonic-step contract
# -------------------------------------------------------------------------


def test_handle_drops_backward_step_with_warning(tmp_handler):
    # Out-of-order step within the same scope is dropped + warned.
    messages, collector = _capture_logger_messages(tmp_handler._logger)
    try:
        tmp_handler.handle(make_event("metric", {"loss": 1.0}, step=10))
        tmp_handler.handle(make_event("metric", {"loss": 0.9}, step=5))
    finally:
        tmp_handler._logger.removeHandler(collector)

    log_path = tmp_handler._base_path / "log.jsonl"
    lines = log_path.read_text().splitlines()
    assert len(lines) == 1, "second (backward-step) event must be dropped"
    assert '"loss": 1.0' in lines[0], (
        f"First (in-order) event must remain on disk; got line: {lines[0]!r}"
    )
    assert any(
        "out-of-order" in m.lower() and "step=5" in m for m in messages
    ), "Should warn that step=5 regressed"


def test_handle_allows_equal_and_forward_steps(tmp_handler):
    # Equal and forward steps within the same scope are recorded.
    tmp_handler.handle(make_event("metric", {"a": 1}, step=3))
    tmp_handler.handle(make_event("metric", {"b": 2}, step=3))  # equal — ok
    tmp_handler.handle(make_event("metric", {"c": 3}, step=4))  # forward — ok
    log_path = tmp_handler._base_path / "log.jsonl"
    lines = log_path.read_text().splitlines()
    assert len(lines) == 3, (
        f"All three equal/forward-step events must be recorded, "
        f"got {len(lines)} lines: {lines}"
    )


def test_handle_tracks_step_per_scope(tmp_handler):
    # Step monotonicity is tracked per scope, not globally.
    tmp_handler.handle(make_event("metric", {"x": 1}, scope="train", step=10))
    # Lower step on a *different* scope must still be recorded.
    tmp_handler.handle(make_event("metric", {"x": 2}, scope="eval", step=1))
    log_path = tmp_handler._base_path / "log.jsonl"
    lines = log_path.read_text().splitlines()
    assert len(lines) == 2, (
        f"Cross-scope events must both be recorded (step monotonicity is "
        f"per-scope), got {len(lines)} lines: {lines}"
    )


def test_handle_records_events_without_step(tmp_handler):
    # Events with step=None never trigger the guard, even after a regression.
    tmp_handler.handle(make_event("metric", {"a": 1}, step=10))
    tmp_handler.handle(make_event("log", {"msg": "no-step"}))  # step=None
    log_path = tmp_handler._base_path / "log.jsonl"
    lines = log_path.read_text().splitlines()
    assert len(lines) == 2, (
        f"step=None events must always be recorded; "
        f"expected 2 lines, got {len(lines)}: {lines}"
    )


def test_read_events_preserves_delivery_order_and_metadata(
    tmp_path: Path,
) -> None:
    """Preserve event fields and delivery order across scopes."""
    writer = gg.LocalStorageHandler(tmp_path)
    events = [
        gg.Event("metric", "train", {"loss": 0.5}, "train.py", 10, step=3),
        gg.Event(
            "log",
            "eval",
            "done",
            "eval.py",
            20,
            level=20,
            step=1,
            time=1.5,
            extra={"name": "status"},
        ),
    ]
    writer.open()
    try:
        for event in events:
            writer.handle(event)
    finally:
        writer.close()

    assert gg.LocalStorageHandler(tmp_path).read_events() == events, (
        "Reading a recording should preserve delivery order and Event fields"
    )


def test_read_events_missing_log_is_read_only(tmp_path: Path) -> None:
    """Return an empty list without creating a recording directory."""
    root = tmp_path / "missing"
    assert gg.LocalStorageHandler(root).read_events() == [], (
        "A missing event log should return an empty list"
    )
    assert not root.exists(), "Reading should leave a missing directory absent"


def test_read_events_surfaces_malformed_record(tmp_path: Path) -> None:
    """Surface invalid JSON in a recording."""
    (tmp_path / "log.jsonl").write_text("{\n", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        gg.LocalStorageHandler(tmp_path).read_events()


@pytest.mark.parametrize(
    ("format_", "data"),
    [
        ("json", {"score": 0.5}),
        ("yaml", {"score": 0.5}),
        ("txt", "saved\n"),
        ("csv", "label,score\ntrial,0.5\n"),
    ],
)
def test_read_artifact_uses_latest_matching_event(
    tmp_path: Path, format_: str, data: dict[str, float] | str
) -> None:
    """Decode the last matching artifact across supported formats."""
    writer = gg.LocalStorageHandler(tmp_path)
    writer.open()
    try:
        writer.handle(
            gg.Event(
                "artifact",
                "train",
                "older",
                "run.py",
                1,
                step=5,
                extra={"name": "summary", "format": "txt"},
            )
        )
        writer.handle(
            gg.Event(
                "artifact",
                "eval",
                data,
                "run.py",
                2,
                step=2,
                extra={"name": "summary", "format": format_},
            )
        )
        writer.handle(
            gg.Event(
                "log",
                "eval",
                "later",
                "run.py",
                3,
                extra={"name": "summary"},
            )
        )
    finally:
        writer.close()

    reader = gg.LocalStorageHandler(tmp_path)
    assert reader.read_artifact("summary") == data, (
        "Lookup should decode the last matching artifact in delivery order"
    )
    with pytest.raises(FileNotFoundError, match="No recorded artifact 'sum'"):
        reader.read_artifact("sum")


@pytest.mark.parametrize(
    ("payload", "error", "message"),
    [
        ("artifacts/missing.txt", FileNotFoundError, r"missing\.txt"),
        ("../outside.txt", ValueError, "Artifact path is outside"),
    ],
)
def test_read_artifact_rejects_unavailable_payload(
    tmp_path: Path, payload: str, error: type[Exception], message: str
) -> None:
    """Reject missing payloads and paths outside the recording."""
    event = gg.Event(
        "artifact", "global", payload, "run.py", 1, extra={"name": "summary"}
    )
    (tmp_path / "log.jsonl").write_text(
        json.dumps(event.to_dict()) + "\n", encoding="utf-8"
    )
    reader = gg.LocalStorageHandler(tmp_path)

    with pytest.raises(error, match=message):
        reader.read_artifact("summary")


def test_array_archive_round_trip(tmp_path: Path) -> None:
    """Preserve array metadata and values in a NumPy-readable archive."""
    path = tmp_path / "trajectory.archive"
    arrays = {
        "profile": np.arange(12, dtype=">f4").reshape(3, 4)[:, ::2],
        "rms": np.array(np.nan, dtype=np.float32),
        "empty": np.empty((0, 2), dtype=np.int16),
        "valid": np.array([True, False]),
        "速度": np.array([1 + 2j], dtype=np.complex64),
    }
    gg.save_arrays(str(path), arrays)
    restored = gg.load_arrays(path)

    assert restored.keys() == arrays.keys(), (
        "NPZ should preserve all array names"
    )
    with ZipFile(path) as zip_file:
        for name, expected in arrays.items():
            assert (
                zip_file.getinfo(f"{name}.npy").compress_type == ZIP_DEFLATED
            ), f"NPZ member {name!r} should be compressed"
            assert restored[name].dtype == expected.dtype, (
                f"NPZ member {name!r} should retain its dtype"
            )
            assert restored[name].shape == expected.shape, (
                f"NPZ member {name!r} should retain its shape"
            )
            np.testing.assert_array_equal(
                restored[name], expected, err_msg=f"Changed values for {name!r}"
            )


def test_load_arrays_reads_existing_numpy_archive(tmp_path: Path) -> None:
    """Read a trajectory archive produced directly by NumPy."""
    path = tmp_path / "trajectory.npz"
    choices = np.array([2, 1, 0], dtype=np.int32)
    np.savez_compressed(path, choice=choices)

    restored = gg.load_arrays(str(path))
    np.testing.assert_array_equal(
        restored["choice"],
        choices,
        err_msg="Legacy choices should be preserved",
    )


def test_save_arrays_failure_preserves_existing_archive(tmp_path: Path) -> None:
    """Preserve the destination and clean up after a failed write."""
    path = tmp_path / "trajectory.npz"
    gg.save_arrays(path, {"choice": np.array([1])})
    original = path.read_bytes()

    with (
        patch.object(Path, "replace", side_effect=OSError("replace failed")),
        pytest.raises(OSError, match="replace failed"),
    ):
        gg.save_arrays(path, {"choice": np.array([2])})

    assert path.read_bytes() == original, (
        "A failed write should keep the old archive"
    )
    assert list(tmp_path.iterdir()) == [path], (
        "A failed write should clean up its temporary file"
    )
    gg.save_arrays(path, {"choice": np.array([3])})
    np.testing.assert_array_equal(
        gg.load_arrays(path)["choice"],
        [3],
        err_msg="A retry should replace the archive",
    )


def test_load_arrays_rejects_pickled_objects(tmp_path: Path) -> None:
    """Reject archives containing object arrays."""
    path = tmp_path / "objects.npz"
    np.savez_compressed(path, invalid=np.array([{}], dtype=object))

    with pytest.raises(ValueError, match="allow_pickle=False"):
        gg.load_arrays(path)


def test_save_arrays_rejects_object_arrays(tmp_path: Path) -> None:
    """Reject objects before NumPy can serialize them with pickle."""
    path = tmp_path / "objects.npz"
    with pytest.raises(ValueError, match="numeric array for 'invalid'"):
        gg.save_arrays(path, {"invalid": np.array([{}], dtype=object)})

    assert not path.exists(), "A rejected object array should leave no archive"

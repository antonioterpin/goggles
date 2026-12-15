import gc
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

import goggles._core.logger as logger_mod
from goggles import Event
from goggles._core.logger import CoreGogglesLogger, CoreTextLogger


@pytest.fixture
def mock_client() -> MagicMock:
    """Mock transport to capture emitted events.

    Returns:
        MagicMock: Transport whose ``emit`` / ``emit_sync`` record calls.
    """
    client = MagicMock()
    client.emit = MagicMock(return_value=None)
    client.emit_sync = MagicMock(return_value=None)
    return client


@pytest.fixture
def patch_bus(
    monkeypatch: pytest.MonkeyPatch, mock_client: MagicMock
) -> MagicMock:
    """Patch get_bus() to return a mock client.

    Args:
        monkeypatch: Fixture used to replace routing `get_bus`.
        mock_client: Mock client fixture returned by `mock_client`.

    Returns:
        MagicMock: Patched mock client.
    """
    monkeypatch.setattr("goggles._core.routing.get_bus", lambda: mock_client)
    return mock_client


@pytest.fixture
def text_logger(patch_bus: MagicMock) -> CoreTextLogger:
    """Return a CoreTextLogger bound to a dummy scope.

    Args:
        patch_bus: Patched mock client fixture.

    Returns:
        CoreTextLogger: Text logger under test.
    """
    return CoreTextLogger(name="test", scope="global")


@pytest.fixture
def goggles_logger(patch_bus: MagicMock) -> CoreGogglesLogger:
    """Return a CoreGogglesLogger bound to a dummy scope.

    Args:
        patch_bus: Patched mock client fixture.

    Returns:
        CoreGogglesLogger: Metrics logger under test.
    """
    return CoreGogglesLogger(name="test", scope="global")


# -------------------------------------------------------------------------
# CoreTextLogger tests
# -------------------------------------------------------------------------


def test_bind_creates_new_context(text_logger: CoreTextLogger) -> None:
    """``bind`` returns a derived adapter with merged persistent fields.

    Args:
        text_logger: ``CoreTextLogger`` fixture.
    """
    text_logger._bound = {"old": 1}
    bound_logger = text_logger.bind(scope="run", new=2)
    assert bound_logger.get_bound() == {
        "old": 1,
        "new": 2,
    }, "Bound context mismatch after bind"
    assert bound_logger._scope == "run", "Bound logger scope mismatch"


@pytest.mark.parametrize(
    "level,method",
    [
        (logging.DEBUG, "debug"),
        (logging.INFO, "info"),
        (logging.WARNING, "warning"),
        (logging.ERROR, "error"),
        (logging.CRITICAL, "critical"),
    ],
)
def test_log_methods_emit_event(
    text_logger: CoreTextLogger,
    patch_bus: MagicMock,
    level: int,
    method: str,
) -> None:
    """Each severity method emits an event whose level matches.

    Args:
        text_logger: ``CoreTextLogger`` fixture.
        patch_bus: Patched mock client fixture.
        level: Standard logging level the method should stamp on the event.
        method: Name of the level method to invoke (``debug``, ``info``, ...).
    """
    msg = f"message-{method}"
    getattr(text_logger, method)(msg, step=1, time=123.0, extra_field="x")
    assert patch_bus.emit.called, "patch_bus.emit should have been called"
    event = patch_bus.emit.call_args[0][0]
    # Check Event object attributes (not dict keys)
    assert event.kind == "log", "Event kind should be 'log'"
    assert event.payload == msg, "Event payload should match logged message"
    assert event.level == level, "Event level mismatch"
    assert event.extra["extra_field"] == "x", "Event extra field mismatch"


def test_repr_includes_name_and_bound(text_logger: CoreTextLogger) -> None:
    """``repr`` carries the class, the logger name, and the bound keys.

    Args:
        text_logger: ``CoreTextLogger`` fixture.
    """
    text_logger._bound = {"a": 1}
    rep = repr(text_logger)
    assert "CoreTextLogger" in rep, "repr should include class name"
    assert "a" in rep, "repr should include bound field names"
    assert "test" in rep, "repr should include logger name"


# -------------------------------------------------------------------------
# CoreGogglesLogger tests
# -------------------------------------------------------------------------


def test_push_emits_metric_event(
    goggles_logger: CoreGogglesLogger, patch_bus: MagicMock
) -> None:
    """``push`` emits a metric event carrying the dict payload + step.

    Args:
        goggles_logger: ``CoreGogglesLogger`` fixture.
        patch_bus: Patched mock client fixture.
    """
    metrics = {"loss": 0.1, "acc": 0.9}
    goggles_logger.push(metrics, step=2)
    event = patch_bus.emit.call_args[0][0]
    assert event.kind == "metric", "Event kind should be 'metric'"
    assert event.payload == metrics, "Event payload should match pushed metrics"
    assert event.step == 2, "Event step mismatch"


@pytest.mark.parametrize(
    "shape",
    [(8, 12), (8, 12, 1), (8, 12, 3), (8, 12, 4)],
    ids=["hw", "hw1", "hw3", "hw4"],
)
def test_push_promotes_image_shaped_ndarrays(
    goggles_logger: CoreGogglesLogger,
    patch_bus: MagicMock,
    shape: tuple[int, ...],
) -> None:
    """Image-shaped ndarrays passed to ``push`` are emitted as image events.

    Args:
        goggles_logger: ``CoreGogglesLogger`` fixture.
        patch_bus: Patched mock client fixture.
        shape: Tensor shape under test (parametrized).
    """
    img = np.zeros(shape, dtype=np.uint8)
    goggles_logger.push({"fig": img}, step=3)
    kinds = [c.args[0].kind for c in patch_bus.emit.call_args_list]
    assert kinds == ["image"], (
        f"Image-shaped ndarray should emit a single image event; "
        f"got kinds={kinds}"
    )
    event = patch_bus.emit.call_args_list[0].args[0]
    np.testing.assert_array_equal(event.payload, img)
    assert event.extra["name"] == "fig", (
        f"Image event extra['name'] should be 'fig', "
        f"got {event.extra.get('name')!r}"
    )
    assert event.extra["format"] == "png", (
        f"Image event extra['format'] should be 'png', "
        f"got {event.extra.get('format')!r}"
    )
    assert event.step == 3, f"Image event step should be 3, got {event.step}"


def test_push_keeps_1d_ndarray_as_metric(
    goggles_logger: CoreGogglesLogger, patch_bus: MagicMock
) -> None:
    """1-D ndarrays stay in the metric payload (not promoted to image).

    Args:
        goggles_logger: ``CoreGogglesLogger`` fixture.
        patch_bus: Patched mock client fixture.
    """
    vec = np.arange(4, dtype=np.float32)
    goggles_logger.push({"v": vec}, step=1)
    event = patch_bus.emit.call_args[0][0]
    assert event.kind == "metric", (
        f"1-D ndarray should stay as a metric, got kind={event.kind!r}"
    )
    np.testing.assert_array_equal(event.payload["v"], vec)


def test_push_mixes_scalars_and_images(
    goggles_logger: CoreGogglesLogger, patch_bus: MagicMock
) -> None:
    """``push`` splits a mixed dict into one metric event + per-image events.

    Args:
        goggles_logger: ``CoreGogglesLogger`` fixture.
        patch_bus: Patched mock client fixture.
    """
    img1 = np.zeros((4, 4), dtype=np.uint8)
    img2 = np.zeros((4, 4, 3), dtype=np.uint8)
    goggles_logger.push(
        {"loss": 0.1, "acc": 0.9, "fig1": img1, "fig2": img2}, step=5
    )
    events = [c.args[0] for c in patch_bus.emit.call_args_list]
    kinds = [e.kind for e in events]
    assert kinds.count("metric") == 1, (
        f"Mixed dict should emit exactly one metric event, got kinds={kinds}"
    )
    assert kinds.count("image") == 2, (
        f"Mixed dict with two images should emit two image events, "
        f"got kinds={kinds}"
    )

    metric_event = next(e for e in events if e.kind == "metric")
    assert metric_event.payload == {"loss": 0.1, "acc": 0.9}, (
        f"Metric event payload should contain only the scalars, "
        f"got {metric_event.payload!r}"
    )
    assert metric_event.step == 5, (
        f"Metric event step should be 5, got {metric_event.step}"
    )

    image_names = [e.extra["name"] for e in events if e.kind == "image"]
    assert sorted(image_names) == ["fig1", "fig2"], (
        f"Image events should be named after their dict keys, "
        f"got {sorted(image_names)}"
    )
    for e in events:
        assert e.step == 5, (
            f"Every event from a single push() must share the step; "
            f"got step={e.step} for kind={e.kind!r}"
        )


def test_push_image_only_does_not_emit_empty_metric_event(
    goggles_logger: CoreGogglesLogger, patch_bus: MagicMock
) -> None:
    """Image-only ``push`` must not emit an empty metric event alongside.

    Args:
        goggles_logger: ``CoreGogglesLogger`` fixture.
        patch_bus: Patched mock client fixture.
    """
    img = np.zeros((4, 4), dtype=np.uint8)
    goggles_logger.push({"fig": img}, step=2)
    kinds = [c.args[0].kind for c in patch_bus.emit.call_args_list]
    assert "metric" not in kinds, (
        f"Image-only push() must not emit an empty metric event; "
        f"got kinds={kinds}"
    )


def test_push_forwards_extras_to_image_events(
    goggles_logger: CoreGogglesLogger, patch_bus: MagicMock
) -> None:
    """Extras forwarded to ``push`` reach each promoted image event's extras.

    Args:
        goggles_logger: ``CoreGogglesLogger`` fixture.
        patch_bus: Patched mock client fixture.
    """
    img = np.zeros((4, 4), dtype=np.uint8)
    goggles_logger.push({"fig": img}, step=2, split="train")
    event = patch_bus.emit.call_args[0][0]
    assert event.kind == "image", (
        f"Promoted event should be an image event, got kind={event.kind!r}"
    )
    assert event.extra["split"] == "train", (
        f"Image event should carry the 'split' extra, got extra={event.extra!r}"
    )


def test_scalar_emits_metric_event(
    goggles_logger: CoreGogglesLogger, patch_bus: MagicMock
) -> None:
    """``scalar`` emits a metric event keyed by the metric name.

    Args:
        goggles_logger: ``CoreGogglesLogger`` fixture.
        patch_bus: Patched mock client fixture.
    """
    goggles_logger.scalar("loss", 0.42)
    event = patch_bus.emit.call_args[0][0]
    assert event.kind == "metric", "Event kind should be 'metric' for scalar"
    assert event.payload == {"loss": 0.42}, (
        "Event payload should match scalar metric"
    )


@pytest.mark.parametrize(
    "kind,method,arg_key",
    [
        ("image", "image", "image"),
        ("video", "video", "video"),
        ("artifact", "artifact", "data"),
        ("vector_field", "vector_field", "vector_field"),
        ("trajectories", "trajectories", "trajectories"),
        ("histogram", "histogram", "histogram"),
    ],
)
def test_artifact_like_methods_emit_event(
    goggles_logger: CoreGogglesLogger,
    patch_bus: MagicMock,
    kind: str,
    method: str,
    arg_key: str,
) -> None:
    """Each artifact-like method emits an event of the matching kind.

    Args:
        goggles_logger: ``CoreGogglesLogger`` fixture.
        patch_bus: Patched mock client fixture.
        kind: Expected ``event.kind`` after the call.
        method: Logger method to invoke.
        arg_key: Unused — present for parametrize symmetry.
    """
    del arg_key
    fake_payload = SimpleNamespace(dummy=True)
    kwargs = {}
    if method == "video":
        kwargs["fps"] = 60
    kwargs["step"] = 1
    getattr(goggles_logger, method)(fake_payload, name="foo", **kwargs)
    event = patch_bus.emit.call_args[0][0]
    assert event.kind == kind, f"Event kind should be '{kind}'"
    assert "name" in event.extra, (
        "Event extra should contain 'name' for artifacts"
    )
    assert event.extra["name"] == "foo", "Event extra 'name' mismatch"


def test_histogram_adds_name_and_payload(
    goggles_logger: CoreGogglesLogger, patch_bus: MagicMock
) -> None:
    """``histogram`` emits an event with ``extra['name']`` and payload set.

    Args:
        goggles_logger: ``CoreGogglesLogger`` fixture.
        patch_bus: Patched mock client fixture.
    """
    payload = np.array([1, 2, 3])
    goggles_logger.histogram(payload, name="hist", step=1)
    event = patch_bus.emit.call_args[0][0]
    assert event.kind == "histogram", "Event kind should be 'histogram'"
    assert event.extra["name"] == "hist", (
        "Event extra 'name' mismatch for histogram"
    )
    np.testing.assert_array_equal(
        event.payload, payload, "Event payload mismatch for histogram"
    )


def test_sync_mode_uses_emit_sync(patch_bus: MagicMock) -> None:
    """Ensure ``async_mode=False`` routes through the transport's sync path.

    Args:
        patch_bus: Patched mock client fixture.
    """
    g = CoreGogglesLogger(name="sync", scope="run")

    g.scalar("metric", 1.0, async_mode=False)
    patch_bus.emit_sync.assert_called_once()
    patch_bus.emit.assert_not_called()


def test_async_mode_uses_emit(patch_bus: MagicMock) -> None:
    """Default (async) path should route through ``emit``.

    Args:
        patch_bus: Patched mock client fixture.
    """
    g = CoreGogglesLogger(name="async", scope="run")

    g.scalar("metric", 1.0)
    patch_bus.emit.assert_called_once()
    patch_bus.emit_sync.assert_not_called()


def test_default_level_emits_all_severities(
    text_logger: CoreTextLogger, patch_bus: MagicMock
) -> None:
    """With the default ``NOTSET`` gate every severity reaches the bus.

    Args:
        text_logger: ``CoreTextLogger`` fixture.
        patch_bus: Patched mock client fixture.
    """
    for method in ("debug", "info", "warning", "error", "critical"):
        getattr(text_logger, method)("x")
    assert patch_bus.emit.call_count == 5, (
        f"Default NOTSET gate should let all 5 severities through, "
        f"got {patch_bus.emit.call_count}"
    )


def test_set_level_drops_below_threshold(patch_bus: MagicMock) -> None:
    """``set_level`` drops calls below the threshold and forwards the rest.

    Args:
        patch_bus: Patched mock client fixture.
    """
    logger = CoreTextLogger(name="t", scope="global")
    logger.set_level(logging.INFO)

    logger.debug("drop")
    assert patch_bus.emit.call_count == 0, (
        f"DEBUG must be dropped at level=INFO, got {patch_bus.emit.call_count} "
        f"emit(s)"
    )

    logger.info("keep")
    logger.warning("keep")
    assert patch_bus.emit.call_count == 2, (
        f"INFO + WARNING should both pass at level=INFO, "
        f"got {patch_bus.emit.call_count} emit(s)"
    )


def test_set_level_warning_drops_info_and_debug(
    patch_bus: MagicMock,
) -> None:
    """At ``WARNING`` only WARNING and above propagate.

    Args:
        patch_bus: Patched mock client fixture.
    """
    logger = CoreTextLogger(name="t", scope="global")
    logger.set_level(logging.WARNING)

    logger.debug("drop")
    logger.info("drop")
    assert patch_bus.emit.call_count == 0, (
        f"DEBUG and INFO must be dropped at level=WARNING, "
        f"got {patch_bus.emit.call_count} emit(s)"
    )

    logger.warning("keep")
    logger.error("keep")
    logger.critical("keep")
    assert patch_bus.emit.call_count == 3, (
        f"WARNING, ERROR, CRITICAL should all pass at level=WARNING, "
        f"got {patch_bus.emit.call_count} emit(s)"
    )


def test_level_via_constructor(patch_bus: MagicMock) -> None:
    """Constructor-time ``level=`` is honoured the same as ``set_level``.

    Args:
        patch_bus: Patched mock client fixture.
    """
    logger = CoreTextLogger(name="t", scope="global", level=logging.WARNING)
    logger.info("drop")
    logger.warning("keep")
    assert patch_bus.emit.call_count == 1, (
        f"Constructor-time level=WARNING should drop INFO and keep WARNING, "
        f"got {patch_bus.emit.call_count} emit(s)"
    )


def test_bind_preserves_level(patch_bus: MagicMock) -> None:
    """``bind`` carries the parent level into the derived adapter.

    Args:
        patch_bus: Patched mock client fixture.
    """
    logger = CoreTextLogger(name="t", scope="global", level=logging.WARNING)
    child = logger.bind(scope="run", k=1)
    child.info("drop")
    child.warning("keep")
    assert patch_bus.emit.call_count == 1, (
        "bind() must inherit parent's WARNING level "
        f"(drop INFO, keep WARNING), got {patch_bus.emit.call_count} emit(s)"
    )


def test_set_level_is_logger_local(patch_bus: MagicMock) -> None:
    """``set_level`` only mutates the logger it's called on.

    Args:
        patch_bus: Patched mock client fixture.
    """
    quiet = CoreTextLogger(name="quiet", scope="global")
    quiet.set_level(logging.WARNING)

    loud = CoreTextLogger(name="loud", scope="global")

    quiet.debug("drop")
    loud.debug("keep")
    assert patch_bus.emit.call_count == 1, (
        f"set_level on 'quiet' must not affect 'loud'; "
        f"expected 1 emit, got {patch_bus.emit.call_count}"
    )


def test_get_logger_level_kwarg(patch_bus: MagicMock) -> None:
    """``gg.get_logger(..., level=...)`` propagates to the logger gate.

    Args:
        patch_bus: Patched mock client fixture.
    """
    import goggles as gg  # noqa: PLC0415

    logger = gg.get_logger("x", level=logging.WARNING)
    logger.info("drop")
    logger.warning("keep")
    assert patch_bus.emit.call_count == 1, (
        f"get_logger(level=WARNING) should drop INFO and keep WARNING, "
        f"got {patch_bus.emit.call_count} emit(s)"
    )


# -------------------------------------------------------------------------
# GC / reference-cycle regression tests
# -------------------------------------------------------------------------


def _cycles_created(work, n: int) -> int:
    """Run ``work`` ``n`` times with automatic GC off and return how many
    cyclic objects ``gc.collect`` then has to reclaim.

    Args:
        work: Zero-arg callable exercised in the loop.
        n: Number of iterations.

    Returns:
        Count of uncollectable cyclic objects created by the loop.
    """
    gc.collect()
    gc.disable()
    try:
        for _ in range(n):
            work()
        return gc.collect()
    finally:
        gc.enable()


def test_caller_id_does_not_leak_frame_cycles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_caller_id`` must not leave its own frame in an uncollectable cycle.

    ``inspect.currentframe()`` held in a local makes the frame reference
    itself, so refcounting can never free it; under high-rate logging that
    leaked roughly one call-stack of frames per log call.

    Args:
        monkeypatch: Forces caller capture on regardless of the env var.
    """
    monkeypatch.setattr(logger_mod, "_CAPTURE_CALLER", True)
    logger_mod._caller_id()  # warm any one-time allocation
    leaked = _cycles_created(logger_mod._caller_id, 1000)
    assert leaked == 0, (
        f"_caller_id created {leaked} uncollectable cyclic objects "
        "(its own frame, held in a local, self-references the frame)"
    )


def test_high_rate_logging_does_not_accumulate_cycles(
    goggles_logger: CoreGogglesLogger,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scalar logging must not accumulate gc cycles as call volume grows.

    A frame cycle per call scales linearly with call count; the cyclic count
    must instead stay flat regardless of volume.

    Args:
        goggles_logger: Metrics logger bound to a mock bus.
        monkeypatch: Forces caller capture on regardless of the env var.
    """
    monkeypatch.setattr(logger_mod, "_CAPTURE_CALLER", True)

    def _log() -> None:
        goggles_logger.scalar("metric", 1.0)

    few = _cycles_created(_log, 200)
    many = _cycles_created(_log, 2000)
    assert many <= few + 100, (
        f"logging leaks cycles that scale with volume: {few} -> {many} "
        "cyclic objects for 200 -> 2000 calls"
    )


def test_caller_id_returns_sentinel_on_shallow_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_caller_id`` returns the unknown-caller sentinel when the stack is too
    shallow to walk -- and still drops its frame on that path.

    Args:
        monkeypatch: Forces caller capture on and stubs a shallow frame.
    """
    monkeypatch.setattr(logger_mod, "_CAPTURE_CALLER", True)
    monkeypatch.setattr(
        logger_mod.inspect,
        "currentframe",
        lambda: SimpleNamespace(f_back=None),
    )
    assert logger_mod._caller_id() == logger_mod._UNKNOWN_CALLER


@pytest.mark.parametrize("async_mode", [False, True])
def test_dictionary_batches_scalars_and_vectors(
    goggles_logger: CoreGogglesLogger, patch_bus: MagicMock, async_mode: bool
) -> None:
    """Keep scalar and indexed vector data in a batch for each call."""
    logger = goggles_logger.bind(scope="run.train", source="sim")
    data = {
        "loss": np.float32(0.5),
        "/reward": 3,
        "vector": np.array([1, 2]),
        "singleton": np.array([[4]]),
    }
    for step in (3, 3, 4):
        logger.dictionary("stats", data, step, time=1.25, async_mode=async_mode)

    emit = patch_bus.emit if async_mode else patch_bus.emit_sync
    events: list[Event] = [call.args[0] for call in emit.call_args_list]
    assert [event.step for event in events] == [3, 3, 4], (
        "Each dictionary call must dispatch one batch at its supplied step"
    )
    for event in events:
        assert (event.kind, event.scope, event.time, event.extra) == (
            "metric",
            "run.train",
            1.25,
            {"source": "sim"},
        ), "The batch must retain the scope, timestamp, and bound metadata"
        assert event.payload == {
            "stats/loss": 0.5,
            "stats/reward": 3.0,
            "stats/vector_0": 1.0,
            "stats/vector_1": 2.0,
            "stats/singleton": 4.0,
        }, "The batch must retain scalar values and indexed vector names"


def test_dictionary_batches_scalars_alongside_media(
    goggles_logger: CoreGogglesLogger, patch_bus: MagicMock
) -> None:
    """Batch scalars and preserve separate media and error events."""
    image = np.zeros((2, 2, 4), dtype=np.uint8)
    field = np.zeros((2, 2, 2))
    goggles_logger.dictionary(
        "stats",
        {"a": 1, "image": image, "field": field, "bad": object(), "b": 2},
        7,
        async_mode=False,
        format="png",
    )
    events: list[Event] = [
        call.args[0] for call in patch_bus.emit_sync.call_args_list
    ]
    by_kind = {event.kind: event for event in events}
    assert len(events) == 4 and by_kind.keys() == {
        "metric",
        "image",
        "vector_field",
        "log",
    }, "Mixed input must emit one scalar batch, two media events, and one error"
    assert by_kind["metric"].payload == {"stats/a": 1.0, "stats/b": 2.0}, (
        "Scalars separated by media must share a metric event"
    )
    assert by_kind["image"].extra == {"name": "stats/image", "format": "png"}, (
        "Image dispatch must preserve its qualified name and format"
    )
    assert (by_kind["vector_field"].extra or {}).get("name") == "stats/field", (
        "Vector field dispatch must preserve its qualified name"
    )
    np.testing.assert_array_equal(
        by_kind["image"].payload,
        image,
        err_msg="Image pixels must be preserved",
    )
    np.testing.assert_array_equal(
        by_kind["vector_field"].payload,
        field,
        err_msg="Vector field values must be preserved",
    )
    assert "topic=bad" in by_kind["log"].payload, (
        "The error must identify the unsupported key"
    )


def test_dictionary_keeps_repeated_metrics_after_conversion_error(
    goggles_logger: CoreGogglesLogger, patch_bus: MagicMock
) -> None:
    """Keep repeated measurements even when a later conversion fails."""
    with pytest.raises(ValueError, match="could not convert"):
        goggles_logger.dictionary(
            "stats",
            {"vector": np.array([1, 2]), "vector_0": 3, "bad": np.array(["x"])},
            7,
            async_mode=False,
        )
    assert [
        call.args[0].payload for call in patch_bus.emit_sync.call_args_list
    ] == [
        {"stats/vector_0": 1.0, "stats/vector_1": 2.0},
        {"stats/vector_0": 3.0},
    ], "Both values for a repeated metric must survive a later conversion error"

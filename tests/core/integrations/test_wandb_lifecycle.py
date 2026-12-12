"""Verify W&B lifecycle ordering and shutdown on local transports."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from queue import Queue
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import goggles as gg
import goggles._core.integrations.wandb as wandb_module
from goggles._core.integrations.wandb import WandBHandler
from goggles._core.transport import LocalTransport

_WAIT = 10


class _Run:
    """Record W&B writes and gate finalization for ordering tests."""

    def __init__(self) -> None:
        """Initialize the row recorder and the finish gate."""
        self.rows: Queue[tuple[int | None, dict[str, Any]]] = Queue()
        self.finish_entered = threading.Event()
        self.allow_finish = threading.Event()
        self.finish_thread: threading.Thread | None = None
        self.finishes = 0

    def log(self, values: dict[str, Any], step: int | None = None) -> None:
        """Record a history row and detect writes after finalization starts.

        Args:
            values: W&B history payload.
            step: Explicit history step, when supplied.
        """
        assert not self.finish_entered.is_set(), "Writes must precede finish"
        self.rows.put((step, dict(values)))

    def finish(self) -> None:
        """Signal worker entry and wait for the test to release finish."""
        self.finish_thread = threading.current_thread()
        self.finishes += 1
        self.finish_entered.set()
        assert self.allow_finish.wait(_WAIT), "Test must release W&B finish"


class _SDK:
    """Supply fake W&B runs with independently gated lifecycle operations."""

    def __init__(self) -> None:
        """Create an active run and a second run with gated init."""
        self.active = _Run()
        self.pending = _Run()
        self.allow_init = threading.Event()
        self.init_entered = threading.Event()
        self.calls: list[tuple[str, threading.Thread]] = []
        self.fail_init = False
        self.active.allow_finish.set()

    def init(self, **kwargs: Any) -> _Run:
        """Return a fake run, gating init for the pending scope.

        Args:
            **kwargs: SDK init options containing the run scope.

        Returns:
            Fake run for the requested scope.

        Raises:
            RuntimeError: If the test injects an initialization failure.
        """
        scope = kwargs["config"]["scope"]
        self.calls.append((scope, threading.current_thread()))
        if scope == "train.active":
            return self.active
        self.init_entered.set()
        assert self.allow_init.wait(_WAIT), "Test must release W&B init"
        if self.fail_init:
            raise RuntimeError("injected init error")
        return self.pending

    def release(self) -> None:
        """Unblock init and finish so cleanup can drain the worker."""
        self.allow_init.set()
        self.pending.allow_finish.set()


class _ObserveClosure:
    """Signal when dispatch has applied a scope closure."""

    def __init__(self, close_scope: Callable[[str], None]) -> None:
        """Capture the host closure callback.

        Args:
            close_scope: Host operation to wrap.
        """
        self.close_scope = close_scope
        self.processed = threading.Event()

    def __call__(self, scope: str) -> None:
        """Apply closure and release the test waiting for it.

        Args:
            scope: Exact W&B scope to close.
        """
        self.close_scope(scope)
        self.processed.set()


def _metric(scope: str, value: int, step: int | None = None) -> gg.Event:
    """Build a scoped metric event with a distinct test payload.

    Args:
        scope: Event routing scope.
        value: Metric identifier and value.
        step: Explicit step or None for automatic stepping.

    Returns:
        Metric event ready for transport.
    """
    return gg.Event(
        kind="metric",
        scope=scope,
        payload={f"m{value}": value},
        filepath="test",
        lineno=1,
        step=step,
    )


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> _SDK:
    """Install a controllable W&B init operation for the test.

    Args:
        monkeypatch: Fixture that restores the real SDK after the test.

    Returns:
        Fake SDK holding the run recorders and lifecycle gates.
    """
    sdk = _SDK()
    monkeypatch.setattr(wandb_module.wandb, "init", sdk.init)
    return sdk


@pytest.mark.parametrize("socket_client", [False, True])
def test_scope_close_during_init_preserves_fifo_and_other_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sdk: _SDK,
    socket_client: bool,
) -> None:
    """Flush an early close in FIFO order while another run keeps logging."""
    socket = str(tmp_path / "host.sock")
    host = LocalTransport(socket)
    producer = LocalTransport(socket) if socket_client else host
    observe_close = _ObserveClosure(host._bus._finish_scope)
    monkeypatch.setattr(host._bus, "_finish_scope", observe_close)
    monkeypatch.setattr(gg, "get_bus", MagicMock(return_value=producer))
    try:
        gg.attach(WandBHandler(), scopes=["train"])
        gg.attach(
            gg.LocalStorageHandler(tmp_path / "storage"), scopes=["train"]
        )
        producer.emit(_metric("train.active", 0))
        assert sdk.active.rows.get(timeout=_WAIT) == (None, {"m0": 0}), (
            "Idle active scope must replay without a later event"
        )

        producer.emit(_metric("train.pending", 1, step=1))
        assert sdk.init_entered.wait(_WAIT), "Pending scope must start init"
        producer.emit(_metric("train.pending", 2, step=1))
        producer.emit(_metric("train.pending", 3, step=2))
        producer.emit(_metric("train.active", 4))
        assert sdk.active.rows.get(timeout=_WAIT) == (None, {"m4": 4}), (
            "Active run must log while another scope is initializing"
        )

        gg.finish_scope("train.pending")
        assert observe_close.processed.wait(_WAIT), (
            "Dispatch must process the close while init is blocked"
        )
        producer.emit(_metric("train.pending", 5))
        sdk.allow_init.set()
        assert sdk.pending.finish_entered.wait(_WAIT), (
            "Early close must trigger finish without another event"
        )
        assert sdk.pending.rows.get(timeout=_WAIT) == (1, {"m1": 1, "m2": 2}), (
            "Replay must merge siblings at the same step in FIFO order"
        )
        assert sdk.pending.rows.get(timeout=_WAIT) == (2, {"m3": 3}), (
            "Close must flush the final staged row"
        )
        producer.emit(_metric("train.active", 6))
        assert sdk.active.rows.get(timeout=_WAIT) == (None, {"m6": 6}), (
            "Active run must log while another scope is finishing"
        )
        gg.finish_scope("train.pending")
    finally:
        sdk.release()
        if socket_client:
            producer.shutdown()
        host.shutdown()
    assert sdk.pending.rows.empty(), "Closed scope must ignore late writes"
    assert sdk.pending.finishes == 1, "Close must finish the run exactly once"
    assert [scope for scope, _ in sdk.calls] == [
        "train.active",
        "train.pending",
    ], "A closed scope must never initialize again"
    assert len({thread for _, thread in sdk.calls}) == 1, (
        "All W&B initializations must use the same worker"
    )
    assert (
        sdk.active.finish_thread is sdk.pending.finish_thread is sdk.calls[0][1]
    ), "Initialization and finalization must share the same worker"
    lines = (tmp_path / "storage" / "log.jsonl").read_text().splitlines()
    assert any(
        json.loads(line).get("payload") == {"m5": 5} for line in lines
    ), "Scope closure must affect only the W&B handler"


def test_host_sync_orders_after_scope_close(tmp_path: Path, sdk: _SDK) -> None:
    """Order synchronous host writes with queued events and closure."""
    host = LocalTransport(str(tmp_path / "host.sock"))
    try:
        host.attach([WandBHandler().to_dict()], ["train"])
        host.emit_sync(_metric("train.active", 1))
        assert sdk.active.rows.get(timeout=_WAIT) == (None, {"m1": 1}), (
            "Sync write must follow the queued attach"
        )
        host.emit(_metric("train.active", 2))
        host.finish_scope("train.active")
        host.emit_sync(_metric("train.active", 3))
    finally:
        sdk.release()
        host.shutdown()
    assert sdk.active.rows.get(timeout=_WAIT) == (None, {"m2": 2}), (
        "Earlier async write must survive closure"
    )
    assert sdk.active.rows.empty(), "Sync write must follow the queued close"
    assert sdk.active.finishes == 1, "Closed run must finish exactly once"


@pytest.mark.parametrize("attach_second", [False, True])
def test_shutdown_replays_initializing_detached_handler(
    tmp_path: Path,
    sdk: _SDK,
    monkeypatch: pytest.MonkeyPatch,
    attach_second: bool,
) -> None:
    """Wait for a detached handler to replay and finish during shutdown."""
    host = LocalTransport(str(tmp_path / "host.sock"))
    drained = threading.Event()
    close_bus = host._bus.shutdown
    monkeypatch.setattr(
        host._bus, "shutdown", _ObserveShutdown(close_bus, drained)
    )
    closing = threading.Thread(target=host.shutdown, daemon=True)
    close_spy = patch.object(
        WandBHandler, "close", autospec=True, side_effect=WandBHandler.close
    )
    observed = close_spy.start()
    try:
        first = WandBHandler(run_name="first")
        second = WandBHandler(name="other")
        host.attach([first.to_dict()], ["train.pending"])
        if attach_second:
            host.attach([second.to_dict()], ["train.active"])
        host.emit(_metric("train.pending", 7, step=3))
        assert sdk.init_entered.wait(_WAIT), "Detached run must be initializing"
        host.detach(first.name, "train.pending")
        host.emit_sync(_metric("train.active", 8))
        closing.start()
        assert drained.wait(_WAIT), "Detach must allow transport drain to exit"
        sdk.allow_init.set()
        assert sdk.pending.finish_entered.wait(_WAIT), (
            "Shutdown must claim and finish the detached init result"
        )
        assert closing.is_alive(), "Shutdown must wait for in-flight finish"
        assert sdk.pending.rows.get(timeout=_WAIT) == (3, {"m7": 7}), (
            "Shutdown must flush the detached handler's buffered event"
        )
    finally:
        sdk.release()
        if closing.ident is None:
            host.shutdown()
        else:
            closing.join(_WAIT)
        close_spy.stop()
    assert not closing.is_alive(), "Shutdown must finish after W&B unblocks"
    expected = [first.name, second.name] if attach_second else [first.name]
    assert sorted(
        call.args[0].name for call in observed.call_args_list
    ) == sorted(expected), (
        "Shutdown must close each attached or detached handler exactly once"
    )
    assert sdk.active.finishes == int(attach_second), (
        "Shutdown must also finish attached runs when present"
    )


class _ObserveShutdown:
    """Signal when host shutdown has drained ingress."""

    def __init__(
        self,
        shutdown: Callable[[float | None], None],
        drained: threading.Event,
    ) -> None:
        """Capture the bus shutdown callback and its entry signal.

        Args:
            shutdown: Bus operation to wrap.
            drained: Signal that transport has reached bus shutdown.
        """
        self.shutdown = shutdown
        self.drained = drained

    def __call__(self, timeout: float | None = None) -> None:
        """Signal that ingress is drained and invoke bus shutdown.

        Args:
            timeout: Shutdown timeout forwarded to the bus.
        """
        self.drained.set()
        self.shutdown(timeout)


def test_hosted_reinit_is_validated() -> None:
    """Reject hosted reinit modes that can reuse another run."""
    with pytest.raises(ValueError, match="Hosted W&B requires"):
        gg.attach(WandBHandler(reinit="return_previous"))


def test_failed_init_does_not_retry_or_block_other_scopes(
    tmp_path: Path, sdk: _SDK, caplog: pytest.LogCaptureFixture
) -> None:
    """Report init failure and continue initializing other scopes."""
    host = LocalTransport(str(tmp_path / "host.sock"))
    sdk.fail_init = True
    try:
        host.attach([WandBHandler().to_dict()], ["train"])
        host.emit(_metric("train.pending", 1))
        assert sdk.init_entered.wait(_WAIT), "Failing scope must start init"
        host.emit(_metric("train.pending", 2))
        host.emit_sync(_metric("train.active", 3))
        sdk.allow_init.set()
        assert sdk.active.rows.get(timeout=_WAIT) == (None, {"m3": 3}), (
            "A failed init must not stop the worker"
        )
        host.emit_sync(_metric("train.pending", 4))
    finally:
        sdk.release()
        host.shutdown()
    assert "discarded 2 events" in caplog.text, (
        "Init failure must report the number of discarded events"
    )
    assert [scope for scope, _ in sdk.calls] == [
        "train.pending",
        "train.active",
    ], "Subsequent events must not retry the failed scope"


def test_bounded_shutdown_allows_late_wandb_cleanup(
    tmp_path: Path, sdk: _SDK
) -> None:
    """Finish replay and stop the worker after a bounded shutdown returns."""
    host = LocalTransport(str(tmp_path / "host.sock"))
    try:
        host.attach([WandBHandler().to_dict()], ["train"])
        host.emit_sync(_metric("train.pending", 1, step=2))
        assert sdk.init_entered.wait(_WAIT), "Run must be initializing"
        host.shutdown(timeout=0.1)
        assert not sdk.pending.finish_entered.is_set(), (
            "Shutdown must leave a blocked initialization in progress"
        )
    finally:
        sdk.release()
        host.shutdown()
    worker = sdk.calls[0][1]
    worker.join(_WAIT)
    assert not worker.is_alive(), "Worker must exit once late cleanup finishes"
    assert sdk.pending.finishes == 1, "Late cleanup must finish the run once"
    assert sdk.pending.rows.get(timeout=_WAIT) == (2, {"m1": 1}), (
        "Late cleanup must replay the event before closing"
    )


def test_scope_closed_before_attachment_keeps_wandb_lazy(
    tmp_path: Path, sdk: _SDK
) -> None:
    """Remember an early closure without constructing the W&B integration."""
    host = LocalTransport(str(tmp_path / "host.sock"))
    try:
        host.finish_scope("train.pending")
        host.emit_sync(_metric("train.pending", 1))
        assert host._bus._wandb_lifecycle is None, (
            "A host with no W&B handlers must not construct its integration"
        )
        host.attach([WandBHandler().to_dict()], ["train"])
        host.emit_sync(_metric("train.pending", 2))
        host.emit_sync(_metric("train.active", 3))
        assert sdk.active.rows.get(timeout=_WAIT) == (None, {"m3": 3}), (
            "The first attachment must accept events for an open scope"
        )
    finally:
        sdk.release()
        host.shutdown()
    assert [scope for scope, _ in sdk.calls] == ["train.active"], (
        "The first W&B attachment must honor existing scope closures"
    )


def test_pending_wandb_events_snapshot_mutable_data(
    tmp_path: Path, sdk: _SDK
) -> None:
    """Replay the data present when each event entered the W&B buffer."""
    host = LocalTransport(str(tmp_path / "host.sock"))
    first = {"nested": {"value": 1}}
    second = {"samples": [2, 3]}
    extra = {"metadata": {"label": "original"}}
    try:
        host.attach([WandBHandler().to_dict()], ["train"])
        host.emit_sync(gg.Event("metric", "train.pending", first, "test", 1))
        assert sdk.init_entered.wait(_WAIT), "First event must start gated init"
        host.emit_sync(
            gg.Event("metric", "train.pending", second, "test", 2, extra=extra)
        )
        first["nested"]["value"] = 10
        second["samples"].append(4)
        extra["metadata"]["label"] = "changed"
        sdk.allow_init.set()
        assert sdk.pending.rows.get(timeout=_WAIT) == (
            None,
            {"nested.value": 1},
        ), "The first buffered event must retain its original nested payload"
        assert sdk.pending.rows.get(timeout=_WAIT) == (
            None,
            {"samples": [2, 3], "metadata.label": "original"},
        ), "Later buffered events must retain payload and metadata"
    finally:
        sdk.release()
        host.shutdown()

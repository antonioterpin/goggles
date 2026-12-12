"""WandB integration handler for Goggles logging framework."""

from __future__ import annotations

import inspect
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from queue import SimpleQueue
from typing import Any, ClassVar, Literal, TypeAlias, cast

import numpy as np
import plotly.graph_objects as go
import wandb
from typing_extensions import Self

from goggles.media import create_numpy_vector_field_visualization
from goggles.types import Event, Kind

from ._step_guard import StepGuard


def create_plotly_trajectories_figure(trajectories: np.ndarray) -> Any:
    """Render trajectories as an interactive Plotly figure.

    Each path is drawn as line+marker segments whose color encodes the
    per-step speed ``||x[t+1] - x[t]||``. All trajectories share a
    single trace (separated by NaNs) so the figure has one colorbar.
    Lives in the W&B integration so plotly stays in the ``wandb`` extra.

    Args:
        trajectories: Array of shape ``(N, L, dim)`` with ``dim`` in
            ``{2, 3}`` and ``L >= 2``.

    Returns:
        A ``plotly.graph_objects.Figure``.

    Raises:
        ValueError: If the input shape or dimension is invalid.
    """
    if trajectories.ndim != 3:
        raise ValueError(
            "Trajectories must have shape (N, L, dim); "
            f"got {trajectories.shape}."
        )
    N, L, dim = trajectories.shape
    if dim not in (2, 3):
        raise ValueError(f"Trajectories dim must be 2 or 3; got {dim}.")
    if L < 2:
        raise ValueError(f"Trajectories must have length L >= 2; got {L}.")

    # Per-step speed; pad to L by repeating the last value so each
    # vertex (not just each segment) has a color.
    deltas = np.diff(trajectories, axis=1)
    speed = np.linalg.norm(deltas, axis=-1)
    speed_per_pt = np.concatenate([speed, speed[:, -1:]], axis=1)

    # NaN-separate trajectories so a single Plotly trace renders them
    # as disjoint paths with a shared colorbar.
    nan_pt = np.full((1, dim), np.nan, dtype=trajectories.dtype)
    nan_speed = np.array([np.nan], dtype=speed_per_pt.dtype)
    pts_chunks: list[np.ndarray] = []
    speed_chunks: list[np.ndarray] = []
    for n in range(N):
        pts_chunks.append(trajectories[n])
        speed_chunks.append(speed_per_pt[n])
        if n < N - 1:
            pts_chunks.append(nan_pt)
            speed_chunks.append(nan_speed)
    pts = np.concatenate(pts_chunks, axis=0)
    color = np.concatenate(speed_chunks)

    marker = {
        "color": color,
        "colorscale": "Viridis",
        "cmin": float(np.nanmin(color)),
        "cmax": float(np.nanmax(color)),
        "size": 2,
        "showscale": True,
        "colorbar": {"title": "speed"},
    }
    line = {"color": "rgba(110,110,110,0.45)", "width": 2}

    starts = trajectories[:, 0]
    ends = trajectories[:, -1]
    start_marker = {
        "symbol": "circle-open",
        "size": 6 if dim == 2 else 4,
        "color": "black",
        "line": {"width": 1.2, "color": "black"},
    }
    end_marker = {
        "symbol": "circle",
        "size": 6 if dim == 2 else 4,
        "color": "black",
    }

    if dim == 3:
        trace = go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="lines+markers",
            line=line,
            marker=marker,
            connectgaps=False,
            showlegend=False,
        )
        starts_trace = go.Scatter3d(
            x=starts[:, 0],
            y=starts[:, 1],
            z=starts[:, 2],
            mode="markers",
            marker=start_marker,
            name="start",
        )
        ends_trace = go.Scatter3d(
            x=ends[:, 0],
            y=ends[:, 1],
            z=ends[:, 2],
            mode="markers",
            marker=end_marker,
            name="end",
        )
        layout = {
            "scene": {
                "xaxis_title": "x",
                "yaxis_title": "y",
                "zaxis_title": "z",
                "aspectmode": "data",
            },
            "margin": {"l": 0, "r": 0, "t": 30, "b": 0},
            "showlegend": True,
            "legend": {"x": 0.0, "y": 1.0},
        }
    else:
        trace = go.Scatter(
            x=pts[:, 0],
            y=pts[:, 1],
            mode="lines+markers",
            line=line,
            marker=marker,
            connectgaps=False,
            showlegend=False,
        )
        starts_trace = go.Scatter(
            x=starts[:, 0],
            y=starts[:, 1],
            mode="markers",
            marker=start_marker,
            name="start",
        )
        ends_trace = go.Scatter(
            x=ends[:, 0],
            y=ends[:, 1],
            mode="markers",
            marker=end_marker,
            name="end",
        )
        layout = {
            "xaxis": {"scaleanchor": "y", "scaleratio": 1, "title": "x"},
            "yaxis": {"title": "y"},
            "margin": {"l": 40, "r": 10, "t": 30, "b": 40},
            "showlegend": True,
            "legend": {"x": 0.0, "y": 1.0},
        }

    return go.Figure(data=[trace, starts_trace, ends_trace], layout=layout)


Run = Any  # wandb.sdk.wandb_run.Run
Reinit: TypeAlias = Literal[
    "default", "return_previous", "finish_previous", "create_new"
]


def _flatten_logs(
    logs: Mapping[str, Any], _parent: str = "", _sep: str = "."
) -> dict[str, Any]:
    """Promote nested-dict values to flat dotted keys for W&B.

    ``{"custom_step": {"time": t}}`` becomes ``{"custom_step.time": t}``. W&B
    stores a nested dict as a multi-level object that can't be selected as a
    chart axis; a flat scalar key can. Only ``Mapping`` values are descended
    into -- media/other objects, scalars, and arrays pass through. On a key
    collision (a literal dotted key and a flattened nested key) the last value
    wins.

    Args:
        logs: Log keys to values; values may be nested mappings.
        _parent: Internal -- dotted prefix accumulated during recursion.
        _sep: Internal -- separator between nesting levels.

    Returns:
        A flat dict with nested-mapping values promoted to dotted keys.
    """
    flat: dict[str, Any] = {}
    for key, value in logs.items():
        full = f"{_parent}{_sep}{key}" if _parent else str(key)
        if isinstance(value, Mapping):
            flat.update(_flatten_logs(value, full, _sep))
        else:
            flat[full] = value
    return flat


class _WandBScopeClosures:
    """Remember exact closures even before a W&B handler attaches."""

    def __init__(self) -> None:
        """Start with no closed scopes."""
        self.closed: set[str] = set()

    def record(self, scope: str) -> None:
        """Close the exact scope for the lifetime of the host.

        Args:
            scope: Scope named by the ordered closure request.
        """
        self.closed.add(scope)


class _WandBLifecycle:
    """Own the W&B worker and managed handlers for a logging host."""

    def __init__(
        self,
        dispatch: Callable[[Callable[[], None]], None],
        closures: _WandBScopeClosures,
    ) -> None:
        """Set up shared W&B state with a worker started on first use.

        Args:
            dispatch: Schedule replay on the host drain thread.
            closures: Scope closures recorded by ordered requests.
        """
        self.dispatch = dispatch
        self.closures = closures
        self._attached: set[WandBHandler] = set()
        self._detached: set[WandBHandler] = set()
        self._jobs: SimpleQueue[Callable[[], None] | None] = SimpleQueue()
        self._thread: threading.Thread | None = None
        self._handlers_changed = threading.Condition()

    def _register(self, handler: WandBHandler) -> None:
        """Track an attached handler until its close completes.

        Args:
            handler: Newly registered W&B handler.
        """
        with self._handlers_changed:
            self._attached.add(handler)

    def detach(self, handler: WandBHandler) -> Callable[[], None]:
        """Take over closure of a handler before the bus unlocks its routes.

        Retirement and any SDK writes run outside the bus lock.

        Args:
            handler: Handler whose last route was removed.

        Returns:
            Retirement operation to run after releasing the routing lock.
        """
        with self._handlers_changed:
            self._attached.remove(handler)
            self._detached.add(handler)
        return partial(handler._retire, self)

    def finish_scope(self, scope: str) -> None:
        """Record closure and request any active run handoffs.

        Args:
            scope: Exact W&B scope to close.
        """
        if scope in self.closures.closed:
            return
        self.closures.record(scope)
        with self._handlers_changed:
            handlers = self._attached.copy()
        for handler in handlers:
            handler._finish_scope(self, scope)

    def _submit(self, job: Callable[[], None]) -> None:
        """Queue lifecycle work and start the worker on first use.

        Args:
            job: Initialization or finalization operation.
        """
        with self._handlers_changed:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._work, name="goggles-wandb", daemon=True
                )
                self._thread.start()
            self._jobs.put(job)

    def _release_detached(self, handler: WandBHandler) -> None:
        """Release a detached handler once the worker owns its remaining work.

        Args:
            handler: Retired handler with no pending init results.
        """
        with self._handlers_changed:
            self._detached.discard(handler)

    def _handler_closed(self, handler: WandBHandler) -> None:
        """Record handler completion and wake host shutdown.

        Args:
            handler: Handler that has closed and waited for its jobs.
        """
        with self._handlers_changed:
            self._attached.discard(handler)
            self._detached.discard(handler)
            self._handlers_changed.notify_all()

    def close(self) -> None:
        """Close remaining detached handlers and join the lifecycle worker.

        EventBus closes attached handlers. The stop marker follows all jobs
        once those handlers have completed, including any queued detached work.
        """
        with self._handlers_changed:
            detached = self._detached.copy()
        for handler in detached:
            handler.close()
        with self._handlers_changed:
            while self._attached:
                self._handlers_changed.wait()
            thread = self._thread
            if thread is not None:
                self._jobs.put(None)
        if thread is not None:
            thread.join()

    def _work(self) -> None:
        """Run lifecycle jobs in queue order until the stop marker arrives."""
        while (job := self._jobs.get()) is not None:
            job()


class WandBHandler:
    """Forward Goggles events to W&B runs (supports concurrent scopes).

    Each scope corresponds to a distinct W&B run that remains active until
    explicitly closed. Compatible with the `Handler` protocol used by the
    EventBus.

    Out-of-order steps (``event.step`` strictly less than the highest step
    previously seen on the same scope) are dropped with a warning, so the
    W&B run timeline is non-decreasing per scope. Events with
    ``step is None`` are forwarded unchanged. Artifact events are
    step-less and bypass the check.

    Attributes:
        name: Stable handler identifier.
        capabilities: Supported event kinds
            ({"metric", "image", "video",
            "artifact", "histogram", "vector_field"}).
        GLOBAL_SCOPE: The default scope name for events w/o an explicit scope.

    """

    name: str = "wandb"
    capabilities: ClassVar[frozenset[Kind]] = frozenset(
        {
            "metric",
            "image",
            "video",
            "artifact",
            "histogram",
            "vector_field",
            "trajectories",
        }
    )
    GLOBAL_SCOPE: ClassVar[str] = "global"
    _WANDB_INIT_RESERVED_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"project", "entity", "name", "config", "group", "tags", "reinit"}
    )

    def __init__(
        self,
        project: str | None = None,
        entity: str | None = None,
        run_name: str | None = None,
        config: Mapping[str, Any] | None = None,
        group: str | None = None,
        tags: Sequence[str] | None = None,
        reinit: Reinit = "create_new",
        wandb_init_kwargs: Mapping[str, Any] | None = None,
        name: str = "wandb",
        *,
        console_scopes: Sequence[str] = (),
        system_metrics_scopes: Sequence[str] = (),
    ) -> None:
        """Initialize the W&B handler.

        Console capture and system metrics are enabled only for exact scope
        names listed in ``console_scopes`` and ``system_metrics_scopes``.
        Console capture uses W&B's ``"auto"`` mode for listed scopes and
        ``"off"`` otherwise. These options determine ``console`` and
        ``x_disable_stats`` in ``wandb_init_kwargs["settings"]``; all other
        W&B settings are forwarded unchanged.

        Args:
            project: W&B project name.
            entity: W&B entity (user or team) name.
            run_name: Base name for W&B runs.
            config: Configuration dictionary to log with the run(s).
            group: W&B group name. Use it to keep related runs together
                in the W&B UI; per-scope runs created by this handler
                share the same group.
            tags: W&B tags applied to every run created by this handler.
                Pass an iterable of strings (e.g. ``["baseline", "v2"]``).
                A bare string is rejected because W&B would silently
                iterate it character by character.
            reinit: W&B reinitialization strategy when opening runs.
                One of:
                {"finish_previous", "return_previous", "create_new", "default"}.
            wandb_init_kwargs: Additional keyword arguments forwarded to
                ``wandb.init``.
            name: Stable handler identifier. The event bus keys handlers
                by it, so give each concurrently attached W&B handler a
                distinct name.
            console_scopes: Exact scopes with W&B console capture enabled.
                Defaults to no enabled scopes.
            system_metrics_scopes: Exact scopes with W&B system metrics
                enabled. Defaults to no enabled scopes.

        Raises:
            ValueError: If `reinit` is not a valid option, or if
                `wandb_init_kwargs` contains invalid or handler-owned keys.
            TypeError: If tags or monitoring scopes are supplied as a bare
                string or contain non-string items.
        """
        self.name = name
        self._logger = logging.getLogger(self.name)
        # Ensure that Goggles logs are not propagated to the root logger
        # to avoid duplicates
        self._logger.propagate = False
        valid_reinit: set[str] = {
            "finish_previous",
            "return_previous",
            "create_new",
            "default",
        }
        if reinit not in valid_reinit:
            raise ValueError(
                f"Invalid reinit value '{reinit}'. Must be one of: "
                f"{', '.join(valid_reinit)}."
            )

        if isinstance(tags, str):
            raise TypeError(
                "tags must be a sequence of strings, not a single str. "
                'Wrap it in a list: tags=["my-tag"].'
            )
        normalized_tags: list[str] | None = None
        if tags is not None:
            normalized_tags = list(tags)
            for item in normalized_tags:
                if not isinstance(item, str):
                    raise TypeError(
                        "tags must contain only strings; "
                        f"got {type(item).__name__}."
                    )

        self._project = project
        self._entity = entity
        self._group = group
        self._tags: list[str] | None = normalized_tags
        self._base_run_name = run_name
        self._config: dict[str, Any] = (
            dict(config) if config is not None else {}
        )
        self._reinit: Reinit = reinit or "finish_previous"
        self._wandb_init_kwargs = self._validate_wandb_init_kwargs(
            wandb_init_kwargs
        )
        for argument, scopes in (
            ("console_scopes", console_scopes),
            ("system_metrics_scopes", system_metrics_scopes),
        ):
            if isinstance(scopes, str):
                raise TypeError(f"{argument} must be a sequence of strings.")
            for item in scopes:
                if not isinstance(item, str):
                    raise TypeError(
                        f"{argument} must contain only strings; "
                        f"got {type(item).__name__}."
                    )
        self._console_scopes = tuple(console_scopes)
        self._system_metrics_scopes = tuple(system_metrics_scopes)
        self._runs: dict[str, Run] = {}
        self._wandb_run: Run | None = None
        self._current_scope: str | None = None
        self._step_guard = StepGuard()
        # Pending writes batched per scope, keyed by step. The W&B cloud
        # backend treats multiple ``run.log({...}, step=N)`` calls at the
        # same N as best-effort merges (a panel can register one key but
        # show "No data available" for sibling keys logged at the same
        # step — see issue #177). Coalesce same-step events into a single
        # commit; a step change or ``close()`` flushes the buffer.
        # ``step is None`` events bypass the buffer to preserve W&B's
        # auto-increment semantics.
        self._pending: dict[str, dict[str, Any]] = {}
        self._lifecycle: _WandBLifecycle | None = None
        self._initializing: dict[str, tuple[Future[Run], list[Event]]] = {}
        self._failed_scopes: set[str] = set()
        self._retired = False
        self._write_lock = threading.Lock()
        self._last_finish: Future[None] | None = None

    @classmethod
    def _validate_wandb_init_kwargs(
        cls, wandb_init_kwargs: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        """Validate extra ``wandb.init`` kwargs and return a dict copy.

        Args:
            wandb_init_kwargs: Additional keyword arguments to forward to
                ``wandb.init``.

        Returns:
            A copied dictionary of validated keyword arguments.

        Raises:
            ValueError: If a key is unknown to ``wandb.init`` or conflicts
                with parameters managed directly by this handler.
        """
        if wandb_init_kwargs is None:
            return {}

        init_kwargs = dict(wandb_init_kwargs)
        reserved = sorted(
            set(init_kwargs).intersection(cls._WANDB_INIT_RESERVED_KEYS)
        )
        if reserved:
            raise ValueError(
                "wandb_init_kwargs cannot override handler-owned "
                f"wandb.init parameters: {', '.join(reserved)}."
            )

        try:
            signature = inspect.signature(wandb.init)
        except (TypeError, ValueError):
            return init_kwargs

        parameters = signature.parameters
        accepts_var_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        unknown = sorted(
            key
            for key in init_kwargs
            if key not in parameters and not accepts_var_kwargs
        )
        if unknown:
            raise ValueError(
                "Unknown wandb.init keyword argument(s) in "
                f"wandb_init_kwargs: {', '.join(unknown)}."
            )

        return init_kwargs

    def can_handle(self, kind: str) -> bool:
        """Return True if the handler supports this event kind.

        Args:
            kind: Kind of event ("log", "metric", "image", "artifact").

        Returns:
            True if the kind is supported, False otherwise.

        """
        return kind in self.capabilities

    def open(self) -> None:
        """Do nothing. Run is initialized on handle."""

    def handle(self, event: Any) -> None:
        """Handle an event directly or admit it to hosted W&B dispatch.

        Standalone handling initializes runs inline. Hosted events for a
        pending run are buffered until initialization completes.

        Args:
            event: The Goggles event to process.
        """
        if self._lifecycle is None:
            self._write(event)
        else:
            self._handle_hosted(event, self._lifecycle)

    def _validate_hosted_reinit(self) -> None:
        """Require hosted initialization to create an independent SDK run.

        Raises:
            ValueError: If the reinit mode is incompatible with hosting.
        """
        if self._reinit != "create_new":
            raise ValueError('Hosted W&B requires reinit="create_new".')

    def _bind_lifecycle(
        self,
        dispatch: Callable[[Callable[[], None]], None],
        lifecycle: _WandBLifecycle | None,
        closures: _WandBScopeClosures | None,
    ) -> _WandBLifecycle:
        """Register a hosted handler, creating the integration on demand.

        Args:
            dispatch: Schedule replay on the host drain thread.
            lifecycle: Shared integration if a W&B handler already attached.
            closures: Scope closures received before the first attachment.

        Returns:
            Shared integration bound to this handler.
        """
        self._validate_hosted_reinit()
        if lifecycle is None:
            lifecycle = _WandBLifecycle(
                dispatch, closures or _WandBScopeClosures()
            )
        lifecycle._register(self)
        self._lifecycle = lifecycle
        return lifecycle

    def _handle_hosted(self, event: Event, lifecycle: _WandBLifecycle) -> None:
        """Write to an active run or buffer the event until initialization.

        The write lock covers run ownership, buffering, and writes. The first
        event for a scope submits its initialization job without waiting.

        Args:
            event: Event received on host dispatch.
            lifecycle: Shared worker and exact-scope closure state.
        """
        scope = event.scope or self.GLOBAL_SCOPE
        with self._write_lock:
            if (
                self._retired
                or scope in self._failed_scopes
                or scope in lifecycle.closures.closed
            ):
                return
            if scope in self._runs:
                self._write(event)
                return
            pending = self._initializing.get(scope)
            if pending is None:
                config = dict((event.extra or {}).get("config_wandb", {}))
                future: Future[Run] = Future()
                self._initializing[scope] = (future, [event])
                lifecycle._submit(
                    partial(self._initialize, lifecycle, scope, config, future)
                )
                return
            events = pending[1]
            events.append(event)
            if len(events) >= 1024 and len(events) & (len(events) - 1) == 0:
                logging.getLogger(__name__).warning(
                    "W&B scope %s has %d events awaiting initialization",
                    scope,
                    len(events),
                )

    def _initialize(
        self,
        lifecycle: _WandBLifecycle,
        scope: str,
        config: dict,
        future: Future[Run],
    ) -> None:
        """Publish the worker's init result and schedule replay on dispatch.

        The future carries the SDK failure or initialized run. The worker leaves
        the event buffer and run table to the handler's writer.

        Args:
            lifecycle: Host worker and dispatch callback scheduler.
            scope: Scope whose run is being initialized.
            config: W&B configuration from the first event.
            future: Destination for the init result or exception.

        Raises:
            RuntimeError: If the SDK returns no run. The worker captures
                this error in the future for dispatch to report.
        """
        try:
            run = self._init_run(scope, config)
            if run is None:
                raise RuntimeError("wandb.init() returned no run")
            future.set_result(run)
        except Exception as exc:
            future.set_exception(exc)
        lifecycle.dispatch(partial(self._replay, lifecycle, scope, future))

    def _replay(
        self, lifecycle: _WandBLifecycle, scope: str, future: Future[Run]
    ) -> None:
        # During shutdown readiness may arrive after the drain has stopped.
        # Wait for the result before claiming replay under the write lock.
        """Claim and replay a scope's buffered events in arrival order.

        Wait for init outside the write lock. Dispatch or a close thread claims
        the buffer under that lock, so only one writer can replay it. Report and
        release failed init buffers. Hand off closing runs after replay.

        Args:
            lifecycle: Shared worker and exact-scope closure state.
            scope: Scope whose init result is ready or pending.
            future: Result of the scope's initialization job.
        """
        error = future.exception()
        with self._write_lock:
            pending = self._initializing.pop(scope, None)
            if pending is None:
                return
            _, events = pending
            if error is not None:
                self._failed_scopes.add(scope)
                logging.getLogger(__name__).error(
                    "W&B init failed for scope %s; discarded %d events",
                    scope,
                    len(events),
                    exc_info=error,
                )
            else:
                self._runs[scope] = future.result()
                for event in events:
                    try:
                        self._write(event)
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "W&B replay failed for scope %s", scope
                        )
                if self._retired or scope in lifecycle.closures.closed:
                    self._handoff(lifecycle, scope)
            if self._retired and not self._initializing:
                lifecycle._release_detached(self)

    def _finish_scope(self, lifecycle: _WandBLifecycle, scope: str) -> None:
        """Hand off an active run for a scope already marked closed by the host.

        The write lock serializes the final flush with replay and normal writes.
        An initializing scope is handed off by replay once init completes.

        Args:
            lifecycle: Shared worker for run finalization.
            scope: Exact scope to finalize.
        """
        with self._write_lock:
            self._handoff(lifecycle, scope)

    def _retire(self, lifecycle: _WandBLifecycle) -> None:
        """Stop accepting events and hand off active runs under the write lock.

        Keep the handler registered for shutdown while init results still need
        replay. This method leaves those results for dispatch or a close thread.

        Args:
            lifecycle: Shared worker and registry of retired handlers.
        """
        with self._write_lock:
            self._retired = True
            for scope in list(self._runs):
                self._handoff(lifecycle, scope)
            if not self._initializing:
                lifecycle._release_detached(self)

    def _handoff(self, lifecycle: _WandBLifecycle, scope: str) -> None:
        """Flush the final row and transfer the run to the worker.

        The caller holds the write lock. Remove the run before submitting finish
        so no writer can use it after the handoff, even if the flush fails.

        Args:
            lifecycle: Shared worker that receives the run.
            scope: Scope whose active run should finish.
        """
        run = self._runs.get(scope)
        if run is None:
            return
        try:
            self._flush_pending(scope)
        except Exception:
            logging.getLogger(__name__).exception(
                "W&B final flush failed for scope %s", scope
            )
        finally:
            del self._runs[scope]
            self._pending.pop(scope, None)
            finish: Future[None] = Future()
            self._last_finish = finish
            lifecycle._submit(partial(self._finish_run, scope, run, finish))

    @staticmethod
    def _finish_run(scope: str, run: Run, finish: Future[None]) -> None:
        """Finalize a run on the worker after its writer has relinquished it.

        Args:
            scope: Scope to identify in failure messages.
            run: SDK run owned by the lifecycle worker.
            finish: Signal that the finalization attempt has returned.
        """
        try:
            run.finish()
        except Exception:
            logging.getLogger(__name__).exception(
                "W&B finish failed for scope %s", scope
            )
        finally:
            finish.set_result(None)

    def _write(self, event: Any) -> None:
        """Apply step checks and forward an event through the W&B handlers.

        Hosted callers hold the write lock and have already published the run.

        Args:
            event: Event from standalone handling, live dispatch, or replay.
        """
        scope = getattr(event, "scope", None) or self.GLOBAL_SCOPE
        kind = getattr(event, "kind", None) or "metric"
        step = getattr(event, "step", None)
        payload = getattr(event, "payload", None)

        # Artifacts are step-less and bypass the monotonic-step check.
        if kind != "artifact" and self._step_guard.check(scope, step):
            self._logger.warning(
                "Dropping out-of-order event (scope=%s, step=%s) -- "
                "step regressed below previously seen max",
                scope,
                step,
            )
            return

        # Copy so our .pop(...) calls don't mutate the shared event.extra
        # that other handlers on the same bus will read afterwards.
        extra = dict(getattr(event, "extra", {}) or {})
        extra_config = extra.pop("config_wandb", {})

        run = self._get_or_create_run(scope, extra_config)

        if kind == "metric":
            self._handle_metric(run, payload, step, extra, scope)
        elif kind in {"image", "video"}:
            self._handle_media(run, kind, payload, step, extra, scope)
        elif kind == "artifact":
            self._handle_artifact(run, payload, extra)
        elif kind == "histogram":
            self._handle_histogram(run, payload, step, extra, scope)
        elif kind == "vector_field":
            self._handle_vector_field(run, payload, step, extra, scope)
        elif kind == "trajectories":
            self._handle_trajectories(run, payload, step, extra, scope)
        else:
            self._logger.warning("Unsupported event kind: %s", kind)

    def _handle_metric(
        self,
        run: Run,
        payload: Any,
        step: int | None,
        extra: dict[str, Any],
        scope: str,
    ) -> None:
        if not isinstance(payload, Mapping):
            raise ValueError(
                "Metric event payload must be a mapping of name->value."
            )
        payload = {k: v for k, v in payload.items() if v is not None}
        if not payload:
            self._logger.warning(
                "Skipping metric log with empty payload (scope=%s).", scope
            )
            return
        for k, v in extra.items():
            payload[k] = v
        self._stage(run, scope, step, payload)

    def _handle_media(
        self,
        run: Run,
        kind: str,
        payload: Any,
        step: int | None,
        extra: dict[str, Any],
        scope: str,
    ) -> None:
        key_name = extra.pop("name", kind)
        items = (
            payload.items()
            if isinstance(payload, Mapping)
            else [(key_name, payload)]
        )
        logs: dict[str, Any] = {}
        for name, value in items:
            if value is None:
                self._logger.warning(
                    "Skipping %s '%s' with None payload (scope=%s).",
                    kind,
                    name,
                    scope,
                )
                continue
            logs[name] = (
                wandb.Image(value)
                if kind == "image"
                else self._build_wandb_video(name, value, extra)
            )
        for k, v in extra.items():
            logs[k] = v
        if logs:
            self._stage(run, scope, step, logs)

    def _build_wandb_video(
        self, name: str, value: Any, extra: Mapping[str, Any]
    ) -> Any:
        fps = int(extra.get("fps", 20))
        fmt = str(extra.get("format", "mp4"))
        if fmt not in {"mp4", "gif"}:
            self._logger.warning(
                "Unsupported video format '%s' for '%s'; defaulting to 'mp4'.",
                fmt,
                name,
            )
            fmt = "mp4"
        prepared = self._prepare_video_for_wandb(value)
        return wandb.Video(prepared, fps=fps, format=fmt)  # pyright: ignore[reportArgumentType]

    def _handle_artifact(
        self, run: Run, payload: Any, extra: dict[str, Any]
    ) -> None:
        """Upload an artifact event to W&B.

        Payload schema (required keys are checked at runtime; unknown
        keys are ignored):

        - ``path`` (str, required): filesystem path to the artifact. If
          ``path`` is a directory, the tree is uploaded recursively via
          ``Artifact.add_dir`` (useful for Orbax / multi-shard
          checkpoints); otherwise it is uploaded as a single file via
          ``Artifact.add_file``. Non-existent paths are skipped with a
          warning.
        - ``name`` (str, optional): artifact name in the W&B collection.
          Defaults to ``"artifact"``.
        - ``type`` (str, optional): artifact type. Defaults to ``"misc"``.
        - ``aliases`` (sequence[str], optional): aliases to attach to
          this version of the artifact, e.g. ``["best"]`` or
          ``["latest", "step-42"]``. ``str``/``bytes`` (also
          ``Sequence``) and non-string elements are rejected with a
          warning so they do not get iterated character-by-character
          into nonsense aliases; the upload still proceeds unaliased.

        Args:
            run: Active W&B run for the artifact's scope.
            payload: Mapping describing the artifact (see schema above).
            extra: Routing metadata attached to the event; forwarded as
                the artifact's ``metadata`` field.
        """
        if not isinstance(payload, Mapping):
            self._logger.warning(
                "Artifact payload must be a mapping; got %r", type(payload)
            )
            return
        path = payload.get("path")
        name = payload.get("name", "artifact")
        art_type = payload.get("type", "misc")
        aliases = payload.get("aliases")
        if not isinstance(path, str):
            self._logger.warning(
                "Artifact missing valid 'path' field; skipping."
            )
            return
        path_obj = Path(path)
        if not path_obj.exists():
            self._logger.warning(
                "Artifact path does not exist: %s; skipping.", path
            )
            return
        if aliases is not None and (
            isinstance(aliases, (str, bytes))
            or not isinstance(aliases, Sequence)
        ):
            self._logger.warning(
                "Artifact 'aliases' must be a sequence of strings, not a "
                "bare str/bytes; got %r; ignoring.",
                type(aliases),
            )
            aliases = None
        if aliases is not None and not all(isinstance(a, str) for a in aliases):
            self._logger.warning(
                "Artifact 'aliases' must contain only strings; got %r; "
                "ignoring.",
                [type(a).__name__ for a in aliases],
            )
            aliases = None
        artifact = wandb.Artifact(name=name, type=art_type, metadata=extra)
        if path_obj.is_dir():
            artifact.add_dir(path)
        else:
            artifact.add_file(path)
        if aliases is None:
            run.log_artifact(artifact)
        else:
            run.log_artifact(artifact, aliases=list(aliases))

    def _handle_histogram(
        self,
        run: Run,
        payload: Any,
        step: int | None,
        extra: dict[str, Any],
        scope: str,
    ) -> None:
        name = extra.pop("name", "histogram")
        static = extra.pop("static", False)
        num_bins = int(extra.pop("num_bins", extra.pop("bins", 64)))

        if not isinstance(payload, (Sequence, np.ndarray)):
            self._logger.warning(
                "Invalid histogram payload for '%s' (scope=%s): "
                "must be a sequence or tuple.",
                name,
                scope,
            )
            return

        logs: dict[str, Any] = {}
        try:
            if static:
                payload_list = list(payload)
                data = [[v] for v in payload_list]
                table = wandb.Table(data=data, columns=["values"])
                logs[name] = wandb.plot.histogram(
                    table, "values", title="Histogram of Random Values"
                )
            else:
                logs[name] = wandb.Histogram(
                    np_histogram=np.histogram(payload, bins=num_bins)
                )
        except Exception as exc:
            self._logger.warning(
                f"Invalid histogram payload for '{name}' "
                f"(scope={scope}): {exc}",
            )
            return

        for k, v in extra.items():
            logs[k] = v
        if logs:
            self._stage(run, scope, step, logs)

    def _handle_vector_field(
        self,
        run: Run,
        payload: Any,
        step: int | None,
        extra: dict[str, Any],
        scope: str,
    ) -> None:
        name = extra.pop("name", "vector_field")
        mode = str(extra.pop("mode", "magnitude"))
        add_colorbar = bool(extra.pop("add_colorbar", False))

        if mode not in {"vorticity", "magnitude"}:
            self._logger.warning(
                f"Unknown vector field visualization mode '{mode}'. "
                "Supported modes are: 'vorticity', 'magnitude'. "
                "The vector field visualization will not be sent to W&B.",
            )
            return
        mode_literal = cast(Literal["vorticity", "magnitude"], mode)

        logs: dict[str, Any] = {}
        items = (
            payload.items()
            if isinstance(payload, Mapping)
            else [(name, payload)]
        )
        for field_name, value in items:
            if value is None:
                self._logger.warning(
                    f"Skipping vector field '{field_name}' with None "
                    f"payload (scope={scope}).",
                )
                continue
            try:
                image = create_numpy_vector_field_visualization(
                    value,
                    mode=mode_literal,
                    add_colorbar=add_colorbar,
                )
                logs[field_name] = wandb.Image(image)
            except Exception as exc:
                self._logger.warning(
                    f"Invalid vector field payload for '{field_name}' "
                    f"(scope={scope}): {exc}",
                )

        for k, v in extra.items():
            logs[k] = v
        if logs:
            self._stage(run, scope, step, logs)

    def _handle_trajectories(
        self,
        run: Run,
        payload: Any,
        step: int | None,
        extra: dict[str, Any],
        scope: str,
    ) -> None:
        name = extra.pop("name", "trajectories")

        logs: dict[str, Any] = {}
        items = (
            payload.items()
            if isinstance(payload, Mapping)
            else [(name, payload)]
        )
        for field_name, value in items:
            if value is None:
                self._logger.warning(
                    f"Skipping trajectories '{field_name}' with None "
                    f"payload (scope={scope}).",
                )
                continue
            try:
                fig = create_plotly_trajectories_figure(value)
                logs[field_name] = wandb.Plotly(fig)
            except Exception as exc:
                self._logger.warning(
                    f"Invalid trajectories payload for '{field_name}' "
                    f"(scope={scope}): {exc}",
                )

        for k, v in extra.items():
            logs[k] = v
        if logs:
            self._stage(run, scope, step, logs)

    def close(self) -> None:
        """Flush scope data and finalize or hand off runs.

        Standalone calls finish runs before returning. Hosted calls replay
        pending events and wait for this handler's finalization jobs.
        """
        lifecycle = self._lifecycle
        if lifecycle is not None:
            try:
                self._close_hosted(lifecycle)
            finally:
                lifecycle._handler_closed(self)
            return
        for scope in list(self._pending.keys()):
            self._flush_pending(scope)
        for run in list(self._runs.values()):
            if run is not None:
                try:
                    run.finish()
                except Exception as exc:
                    self._logger.warning("Failed to finish W&B run: %s", exc)
        self._runs.clear()
        self._pending.clear()
        self._wandb_run = None
        self._current_scope = None

    def _close_hosted(self, lifecycle: _WandBLifecycle) -> None:
        """Retire the handler and claim any replay left after dispatch stops.

        The close thread waits for init results outside the write lock. Run
        finalization stays on the shared worker. The last finish job covers
        this handler's earlier jobs in the worker FIFO.

        Args:
            lifecycle: Shared worker and retirement state for the host.
        """
        self._retire(lifecycle)
        with self._write_lock:
            pending = list(self._initializing.items())
        for scope, (future, _) in pending:
            self._replay(lifecycle, scope, future)
        if self._last_finish is not None:
            self._last_finish.result()

    def to_dict(self) -> dict:
        """Serialize the handler and its monitoring scope lists for attachment.

        Returns:
            The dictionary representation of the handler.
        """
        return {
            "cls": self.__class__.__name__,
            "data": {
                "name": self.name,
                "project": self._project,
                "entity": self._entity,
                "run_name": self._base_run_name,
                "config": self._config,
                "reinit": self._reinit,
                "group": self._group,
                "tags": list(self._tags) if self._tags is not None else None,
                "wandb_init_kwargs": self._wandb_init_kwargs,
                "console_scopes": list(self._console_scopes),
                "system_metrics_scopes": list(self._system_metrics_scopes),
            },
        }

    @classmethod
    def from_dict(cls, serialized: dict) -> Self:
        """De-serialize the handler from its dictionary representation.

        Payloads serialized before the handler carried a name rebuild
        with the class default. Missing monitoring scope lists disable
        console capture and system metrics for every scope.

        Args:
            serialized: The dictionary representation of the handler.

        Returns:
            The reconstructed WandBHandler instance.
        """
        data = serialized.get("data", serialized)
        return cls(
            name=data.get("name", cls.name),
            project=data.get("project"),
            entity=data.get("entity"),
            run_name=data.get("run_name"),
            config=data.get("config"),
            reinit=data.get("reinit", "create_new"),
            group=data.get("group"),
            tags=data.get("tags"),
            wandb_init_kwargs=data.get("wandb_init_kwargs"),
            console_scopes=data.get("console_scopes", ()),
            system_metrics_scopes=data.get("system_metrics_scopes", ()),
        )

    def _stage(
        self,
        run: Run,
        scope: str,
        step: int | None,
        logs: Mapping[str, Any],
    ) -> None:
        """Buffer a log payload for ``scope`` at ``step``.

        Same-step events are merged into a single ``run.log`` commit; a
        step change flushes the previous buffer first. ``step is None``
        bypasses the buffer entirely so W&B's auto-increment semantics
        are preserved for callers that don't pin a step.

        Args:
            run: The W&B run for ``scope`` (already created).
            scope: The scope being logged under.
            step: User-supplied step, or None for auto-increment.
            logs: Mapping of keys to values to merge into the commit.
        """
        logs = _flatten_logs(logs)
        if step is None:
            self._flush_pending(scope)
            run.log(dict(logs))
            return
        pending = self._pending.get(scope)
        if pending is None:
            pending = {"step": step, "logs": {}}
            self._pending[scope] = pending
        elif pending["step"] != step:
            self._flush_pending(scope)
            pending = self._pending.setdefault(
                scope, {"step": step, "logs": {}}
            )
            pending["step"] = step
        pending["logs"].update(logs)

    def _flush_pending(self, scope: str) -> None:
        """Commit any pending logs for ``scope`` in one ``run.log`` call.

        Args:
            scope: The scope whose pending buffer should be flushed.
        """
        pending = self._pending.get(scope)
        if not pending or not pending["logs"]:
            return
        run = self._runs.get(scope)
        if run is not None:
            run.log(pending["logs"], step=pending["step"])
        pending["logs"] = {}
        pending["step"] = None

    def _get_or_create_run(self, scope: str, extra_config: dict) -> Run:
        """Get or create a W&B run with the scope's monitoring settings.

        Args:
            scope: The scope for which to get or create the W&B run.
            extra_config: Additional config to pass when creating a new run.

        Returns:
            The W&B run associated with the given scope.

        """
        run = self._runs.get(scope)
        if run is not None:
            return run
        run = self._init_run(scope, extra_config)
        self._runs[scope] = run
        return run

    def _init_run(self, scope: str, extra_config: dict) -> Run:
        """Create an SDK run with the scope's configuration and monitoring.

        Args:
            scope: Scope used for the run name and monitoring settings.
            extra_config: Per-event configuration merged into the run config.

        Returns:
            Initialized SDK run.
        """
        name = (
            self._base_run_name
            if scope == self.GLOBAL_SCOPE and self._base_run_name
            else f"{self._base_run_name or 'run'}-{scope}"
        )
        init_kwargs = self._wandb_init_kwargs.copy()
        settings = init_kwargs.pop("settings", None)
        monitoring = {
            "console": "auto" if scope in self._console_scopes else "off",
            "x_disable_stats": scope not in self._system_metrics_scopes,
        }
        if isinstance(settings, wandb.Settings):
            settings = settings.model_copy(update=monitoring)
        else:
            settings = {**(settings or {}), **monitoring}

        return wandb.init(
            project=self._project,
            entity=self._entity,
            name=name,
            config={**self._config, "scope": scope, **extra_config},
            group=self._group,
            tags=list(self._tags) if self._tags is not None else None,
            reinit=self._reinit,
            settings=settings,
            **init_kwargs,
        )

    def _prepare_video_for_wandb(self, value: np.ndarray) -> np.ndarray:
        """Normalize video tensors to channels-first layout for W&B.

        Accepted shapes:
        - (F, H, W) — implicit grayscale
        - (F, C, H, W) — channels-first
        - (F, H, W, C) — channels-last (C in {1, 3, 4})
        - (F, T, C, H, W) — batched, channels-first

        Args:
            value: The input video tensor.

        Returns:
            Channels-first video, with 3 or 4 channels preserved: shape
            (F, 3|4, H, W) or (F, T, 3|4, H, W). Grayscale inputs are
            repeated to 3 channels.

        Raises:
            ValueError: If the input has an unsupported dimensionality.
        """
        if value.ndim == 3:
            # (F, H, W) → (F, 1, H, W)
            value = value[:, None, :, :]
        elif value.ndim == 4:
            channels_first_like = value.shape[1] in (1, 3, 4)
            channels_last_like = value.shape[-1] in (1, 3, 4)
            if channels_last_like and not channels_first_like:
                # (F, H, W, C) → (F, C, H, W)
                value = np.moveaxis(value, -1, 1)
            elif channels_first_like and channels_last_like:
                # Ambiguous (e.g. W in {1,3,4}); prefer channels-first,
                # which is the documented canonical layout.
                self._logger.warning(
                    "Ambiguous 4D video shape %s: both axis 1 and axis -1 "
                    "look like channel dimensions; preserving channels-first.",
                    value.shape,
                )
            elif not channels_first_like:
                # Neither axis 1 nor axis -1 has a channel-shaped extent
                # (1/3/4). We can't recover the intended layout — refuse
                # rather than silently mislabel the data.
                raise ValueError(
                    f"4D video has shape {value.shape}; expected channel "
                    "dim (size 1, 3, or 4) at axis 1 (channels-first) "
                    "or axis -1 (channels-last)."
                )
        elif value.ndim == 5:
            # (F, T, C, H, W): the channel dim is axis 2.
            if value.shape[2] not in (1, 3, 4):
                raise ValueError(
                    f"5D video has shape {value.shape}; expected channel "
                    "dim (size 1, 3, or 4) at axis 2 for the documented "
                    "(F, T, C, H, W) layout."
                )
        else:
            raise ValueError(
                f"Video has invalid shape {value.shape}; "
                "expected (F,H,W), (F,C,H,W), (F,H,W,C), or (F,T,C,H,W)."
            )

        if value.shape[1] == 1 and value.ndim == 4:
            # Grayscale → RGB
            value = np.repeat(value, 3, axis=1)

        if value.shape[2] == 1 and value.ndim == 5:
            # Grayscale → RGB
            value = np.repeat(value, 3, axis=2)

        return value

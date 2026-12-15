# Changelog

All notable changes to `robo-goggles` are documented here. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
(pre-1.0: minor bumps may carry breaking changes).

## [Unreleased]

## [0.4.0] - 2026-12-15

### Breaking changes

- Removed the `reinit` argument from `WandBHandler` and its serialized
  configuration. Each scope owns an independent W&B run initialized with
  `reinit="create_new"`. To migrate, remove the `reinit` argument from
  `WandBHandler(...)` calls. (#267)
- W&B console capture and system metrics are disabled by default. Enable
  them independently with `console_scopes` and `system_metrics_scopes`,
  using exact scope names. These options determine W&B's `console` and
  `x_disable_stats` settings. (#265)

### Added

- `PrettyConfig.to_json(allow_nan=False)` supports strict JSON, rejecting
  NaN and infinities before opening the destination file. (#264)
- `gg.finish_scope(scope)` asynchronously closes one exact scope's W&B run
  after its queued events. Other scopes and handlers remain active. (#267)
- `LocalStorageHandler.read_events()` and `read_artifact()` read existing
  local recordings and resolve named artifacts. (#268)
- `gg.save_arrays()` and `gg.load_arrays()` round-trip named numerical arrays
  in compressed NumPy archives, with atomic writes and pickle-free reads.
  (#268)

### Changed

- Dictionary logging batches scalar metrics and vector elements, reducing
  transport frames and handler calls. Repeated metric names flush the batch.
  Media and errors are emitted as encountered and may precede earlier
  buffered scalars; W&B automatic steps advance once per metric batch. (#266)
- W&B initialization and finalization run on a shared background worker.
  Events buffered during initialization replay in order. Detaching a
  handler's last route waits for its pending events and finalization. (#267)
- `GOGGLES_MAX_PENDING_EVENTS` also limits the host-wide W&B initialization
  buffer. Zero leaves it unlimited; at capacity, incoming events requiring
  buffering are dropped with cumulative warnings. (#267)

### Fixed

- Synchronous host logging dispatches inline on the caller's thread.
  Synchronous socket clients wait for host decoding and queue admission.
  (#267)

## [0.3.7] - 2026-10-28

### Fixed

- Idle transport senders, readers, and dispatchers release their last frame
  or payload. Disconnected reader threads leave the host registry, avoiding
  retained resources in long-running hosts. (#251)
- Final frame admission is atomic with shutdown and socket failure. Encoders
  finishing after the sender stops discard their frame and release shared
  memory, including allocations made after shutdown. Synchronous emission
  no longer waits on that stopped sender. (#251)
- Closed hosts reject new attach/detach controls instead of accumulating
  operations without a running dispatcher. Graceful shutdown still drains
  frames already received from clients. (#251)

### Added

- Opt-in `GOGGLES_MAX_PENDING_EVENTS` limits pending data events per transport
  queue. The default remains unbounded. At capacity, new events are dropped;
  rejected client frames release their shared memory. Cumulative drop counts
  are printed to stderr at exponentially spaced counts and at shutdown.
  Ordered control operations bypass the limit. This limits event counts,
  not bytes, and is unsuitable when complete capture is required. (#251)

## [0.3.2] - 2026-08-03

### Added

- **`gg.configure()` is public and can target a custom handler name.** The
  idempotent console setup was reachable but absent from `goggles.__all__`
  and undocumented; it is now part of the public surface and covered in the
  README. Its new `name=` argument selects which console handler to replace
  and attach (defaulting to the `ConsoleHandler` class default, so existing
  callers are unaffected), so applications that namespace their handlers
  (e.g. `"myapp.console"`) also get the last-call-wins semantics. (#224)
- **`WandBHandler` accepts a custom handler name.** The event bus keys handlers
  by name (one host bus per socket, shared across processes), so two
  `WandBHandler`s could never coexist: the second one -- project and all -- was
  silently dropped. Pass `WandBHandler(..., name="wandb.eval")` to attach
  several W&B handlers side by side instead of mutating `handler.name` after
  construction. The name defaults to `"wandb"` and now round-trips through
  `to_dict()`/`from_dict()`; serialized payloads without it (older clients
  attaching to a newer host) still rebuild with the default.
- **Handler naming is documented as the bus-wide dedup key.** A new
  "Handler naming" section in the README (cross-referenced from
  [docs/guides/architecture.md](docs/guides/architecture.md) §3) spells out
  what was previously only implicit: `attach` keys handlers by `name` on the
  single bus shared by every process on a socket, so a name is global
  application state -- one name per output destination, defined once as a
  module-level constant and shared across entry points. On a conflict the
  first registration wins and only the later handler's scopes are merged
  onto it.

### Fixed

- **README multi-scope example routed to the wrong handlers.** The snippet
  called `logger_scope2.bind(scope="scope2")` without assigning the result --
  `bind` returns a new logger and does not mutate the receiver -- so the
  logger kept its original scope and its "logged only by handler2" line
  reached *both* handlers. The neighbouring namespace line, emitted on a
  scope with no attached handler, reached *none*. Both now do what the
  surrounding text claims.
- **Examples no longer share handler names across files.**
  `examples/01_basic_run.py` and `examples/102_decorators.py` both attached
  `"examples.basic.console"` but at different levels, so running both in one
  session silently kept whichever attached first. Every example now declares
  its handler names as module-level constants under a single
  `examples.<topic>.<destination>` scheme.
- **`attach()` now warns when a handler-name conflict silently drops a
  configuration.** Handlers are keyed by `handler.name` and the first writer
  wins, so attaching a second handler under a name that is already registered
  discarded the newcomer -- its level, project, path and every other setting --
  while still merging its scopes onto the *first* instance. That happened
  silently, so a mistyped (or copy-pasted) name looked like it worked and then
  logged with somebody else's configuration. The bus now emits a warning that
  names the handler, lists only the config keys that actually differ (or
  reports that the handler *class* differs), and states that the first
  registration is kept. Re-attaching an identical configuration remains the
  intended idempotent case and stays completely silent. The warning goes to
  the host's stderr -- the same stream `ConsoleHandler` output and the other
  host diagnostics already use -- so it is visible by default in the
  dedicated-host setup (and follows `GOGGLES_HOST_LOG` when that is set).
  Behavior is otherwise unchanged: the first handler still wins, scopes are
  still merged, and no exception is raised.

## [0.3.1] - 2026-06-11

### Fixed

- **Caller capture no longer pins frame stacks until the collector runs.**
  `_caller_id()` held the frame returned by `inspect.currentframe()` in a
  local, so the frame referenced itself -- a cycle refcounting cannot
  reclaim, keeping the whole `f_back` chain (and everything its locals
  reference) alive until a `gc` pass. The frame is now dropped on every
  path. Only relevant when caller capture is on (`GOGGLES_CAPTURE_CALLER`).

## [0.3.0] - 2026-06-10

### Fixed

- **Dedicated host: multi-process apps no longer fragment into duplicate runs.**
  The shared host was reaped (SIGTERM) by whichever process called `finish()`
  or exited first, even while other processes were still connected and logging.
  Each surviving client then respawned its own host, so one multi-process run
  cycled through many hosts -- each opening its own W&B runs, splitting a single
  scope's data across several runs (and leaving timing gaps during the churn).
  The host now **self-reaps only once its last client disconnects** (after
  `GOGGLES_HOST_IDLE_TIMEOUT`, default 5s -- a grace that bridges a transient
  reconnect, shortened on a clean `finish()` so a single-process run winds the
  host down promptly); `finish()`/atexit shut down only the local client,
  never a host other processes are using. One host = one set of handlers = one
  run per scope, for the whole app's lifetime. `finish()` still **waits for the
  host to finalize its handlers (drain + close, e.g. finishing a W&B run) when
  this process was the host's last client**, so the "everything is delivered and
  finalized once `finish()` returns" guarantee is preserved -- without blocking
  one process on its siblings. The host still inherits the spawning process's
  stdout/stderr (so `ConsoleHandler` output appears as before); set the new
  `GOGGLES_HOST_LOG` to capture it to a file instead.

## [0.2.3] - 2026-06-10

### Changed

- **W&B: nested-dict metric metadata is flattened to dotted scalar keys.** Any
  nested dict logged alongside a metric/media event (e.g.
  `logger.scalar("loss", v, step=i, custom_step={"time": t})`) now reaches
  `wandb.log` as flat keys (`custom_step.time`) instead of a nested *object*
  W&B can't select as a chart axis -- so a custom step / physical-time x-axis
  works. This applies to all such values, not only the axis case; charts or
  queries referencing the old nested key must switch to the dotted key. See
  `examples/09_custom_step_axis.py`.

## [0.2.2] - 2026-06-10

### Added

- **Dedicated host process for handlers (on by default).** goggles spawns a
  dedicated subprocess to be the transport host (owning the `EventBus` and
  running every handler, notably the blocking W&B uploader), so the
  application and every other process connect as clients -- keeping logging
  back-pressure from starving the app's latency-critical paths (RPC servers,
  control/sim loops). Set `GOGGLES_DEDICATED_HOST=0` (or `false`/`no`/`off`)
  to host in-process instead (the first process to bind the socket becomes the
  host). Handlers are unchanged (`attach(...)` already ships them to the host
  over the wire); `gg.finish()` drains and terminates the host (with an
  `atexit` backstop). See `examples/08_dedicated_host.py` and
  [docs/guides/transport.md](docs/guides/transport.md).
- **`GOGGLES_HOST_IMPORTS`** -- comma/space-separated modules the dedicated
  host imports at startup, so custom handlers registered via
  `register_handler` can be reconstructed there.
- **`is_host`** is now part of the `Transport` protocol, so callers can tell
  whether they own the bus or connect to a (possibly dedicated) host.

### Fixed

- **Transport host shutdown no longer drops buffered events.** On shutdown
  the host now lets its reader threads drain frames already buffered on
  client sockets (consuming up to EOF for cleanly-disconnected clients)
  before force-waking any still-blocked reader, instead of discarding that
  tail via `SHUT_RDWR`. This is the host-side analogue of the client-side
  `BYE` flush fix and makes `finish()` deliver every event emitted before it
  within the shutdown timeout -- including across the dedicated host process.
- **Shared-memory transport no longer floods `resource_tracker` warnings.**
  The process that creates a shared-memory block for a large payload now
  detaches it from its multiprocessing resource tracker (the consumer unlinks
  the block; a host-startup sweep handles crash leftovers), so logging large
  images/videos no longer prints a "leaked shared_memory" / "No such file"
  warning per payload at exit. Most visible now that handlers run in a
  dedicated host by default, since single-process apps then take the shm path.

## [0.2.1] - 2026-05-24

### Added

- **W&B: `wandb_init_kwargs` escape hatch.** The handler accepts an
  optional `wandb_init_kwargs` mapping forwarded verbatim to
  `wandb.init`, with validation that rejects invalid or handler-owned
  keys. (#210)
- **W&B artifact: directory uploads + aliases.** The artifact payload
  `path` may now point to a directory (uploaded recursively via
  `Artifact.add_dir`), and an optional `aliases` field is forwarded to
  `run.log_artifact` so callers can tag versions (e.g. `["best"]`,
  `["latest"]`). Enables clean Orbax/PyTorch checkpoint uploads
  without tar-balling.

### Fixed

- **W&B artifact**: skip with a warning when `path` does not exist
  instead of crashing the dispatch loop on `Artifact.add_file`.

## [0.2.0] - 2026-05-01

First release after a substantial rework of the transport layer, the
configuration surface, and the public API. **Pre-1.0 versioning rules
apply: this is a breaking release.** Pin to `>=0.1.9,<0.2` if you need
the old behavior.

### Breaking

- **Transport: replace portal RPC with Unix-socket `LocalTransport`.**
  The cross-process backbone is now an in-tree Unix-socket transport
  with explicit framing; the `portal` runtime dependency is gone.
  (#143)
- **Transport: split `transport.py` into a focused package.** Internal
  imports moved under `goggles._core.transport.*`. Public surface
  imported via `goggles` is unchanged; direct imports of internal
  paths must be updated. (#163)
- **Config: drop CLI override helpers.** The `from_cli`-style override
  helpers were removed. Use Hydra/argparse upstream and pass the
  resolved config to `from_config`. (#150)
- **Config: reject private-field overrides in `from_config`.** Keys
  with a leading underscore now raise instead of being silently
  applied. (#155)

### Added

- **`gg.configure()`** shortcut for the common console-only setup. (#166)
- **Per-logger `set_level`** + `level=` kwarg on `get_logger`. (#169)
- **`logger.trajectories`** for particle trajectory logging. (#148)
- **JIT-compatible filter API** (`init_state` + `apply`). (#176)
- **Outliers-rejection filters** + filter registry pluggability. (#119, #105)
- **W&B handler**: vector-field support, `tags=` forwarded to
  `wandb.init`, per-scope monotonic-step guard. (#125, #174, #172)
- **Image promotion**: image-shaped values passed to `push()` are
  routed to the image handlers. (#156)
- **Out-of-order step policy** unified across `LocalStorage` and
  console handlers. (#165)
- **Dict logging.** (#109)
- **`PrettyConfig`** as a drop-in basic config class. (#100)
- **`py.typed` marker** + `Typing :: Typed` classifier so downstream
  type checkers consume goggles' types. (#190)

### Changed

- `basedpyright` and `pydoclint` are no longer runtime dependencies;
  install with `pip install robo-goggles[dev]` to get them. (#189)
- License metadata modernised to PEP 639 SPDX form. (#191)
- CI workflows trigger automatically on push and pull-request; the
  `code-style` job now installs `uv` so the `pydoclint` hook runs
  in CI. (#185)
- Dropped the `pyyaml` runtime dependency in favor of
  `ruamel.yaml`. (#149)

### Fixed

- **Transport (Windows)**: require token handshake on TCP loopback so
  unrelated local clients cannot attach. (#175)
- **Shutdown**: default to unbounded wait and confirm per-handler
  close, fixing premature exits. (#180)
- **W&B**: batch same-step commits to fix unreliable display; do not
  mutate shared `event.extra`; accept channels-last video tensors.
  (#177, #147, #146)
- **Logger**: resolve transport lazily so class-level loggers work
  before the bus is attached. (#164)
- **Filters**: initialize ring-buffer index in `__init__`. (#144)
- **Typing**: covariant `Metrics` type. (#135)

[Unreleased]: https://github.com/antonioterpin/goggles/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/antonioterpin/goggles/compare/v0.3.7...v0.4.0
[0.3.7]: https://github.com/antonioterpin/goggles/compare/v0.3.6...v0.3.7
[0.2.1]: https://github.com/antonioterpin/goggles/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/antonioterpin/goggles/compare/v0.1.9...v0.2.0

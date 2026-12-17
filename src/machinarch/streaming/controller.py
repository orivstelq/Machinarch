"""Playback scheduling, session lifecycle, and a bounded SSE event journal."""

import asyncio
import hashlib
import json
import logging
from collections import Counter, OrderedDict, deque
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from threading import Event
from time import monotonic, perf_counter
from typing import Literal
from uuid import uuid4

from machinarch.learning.detectors import DetectorId
from machinarch.learning.protocol import DatasetKind
from machinarch.neural.protocol import Device
from machinarch.streaming.alarms import Alarm
from machinarch.streaming.drift import Drift, Reference, reference
from machinarch.streaming.engine import (
    MAX_REPLAY_ROWS,
    MAX_REPLAY_SECONDS,
    Cursor,
    CursorState,
    Frame,
    GapPolicy,
    PlaybackSpeed,
    attribution_names,
    delay,
    telemetry_snapshot,
)
from machinarch.streaming.registry import Loaded, PartitionName, Registry
from machinarch.telemetry.acquire import DatasetError
from machinarch.telemetry.synthetic import Scenario

RETAINED_EVENTS = 256
HISTORY = 128
BLOCK_CHECKPOINTS = 32
BUFFERED_CHECKPOINTS = 2
MAX_EVENT_BYTES = 16 * 1024
MAX_CLIENTS = 4
HEARTBEAT_SECONDS = 10
WORK_ROWS = 32
DRIFT_INTERVAL = 256
SEEK_DEADLINE = 180
LOG = logging.getLogger(__name__)
Status = Literal["paused", "running", "seeking", "stopped", "completed", "degraded"]
Action = Literal["start", "pause", "resume", "step", "stop", "seek", "restart"]


class ServiceError(DatasetError):
    def __init__(self, code: str, status: int = 409) -> None:
        super().__init__(code)
        self.code, self.status = code, status


@dataclass(frozen=True, slots=True)
class EventRecord:
    id: int
    message: bytes


class Journal:
    def __init__(self, identity: str, capacity: int = RETAINED_EVENTS) -> None:
        self.identity = identity
        self.events: deque[EventRecord] = deque(maxlen=capacity)
        self.head = 0
        self.changed = asyncio.Event()
        self.closed = False
        self.clients = 0
        self.pressure = self.disconnects = self.peak = 0

    def encode(self, kind: str, payload: dict[str, object], identifier: int | None) -> bytes:
        body = json.dumps(
            {"version": 1, "session_id": self.identity, "type": kind, "data": payload},
            allow_nan=False,
            separators=(",", ":"),
        )
        prefix = f"id: {identifier}\n" if identifier is not None else ""
        data = f"{prefix}event: {kind}\ndata: {body}\n\n".encode()
        if len(data) > MAX_EVENT_BYTES:
            raise ServiceError("event_capacity_exceeded")
        return data

    @property
    def first_cursor(self) -> int:
        return self.events[0].id - 1 if self.events else self.head

    def publish(self, kind: str, payload: dict[str, object]) -> None:
        identifier = self.head + 1
        self.events.append(EventRecord(identifier, self.encode(kind, payload, identifier)))
        self.head = identifier
        self.peak = max(self.peak, len(self.events))
        self.changed.set()

    def validate(self, after: int) -> None:
        if after < self.first_cursor:
            raise ServiceError("resync_required")
        if after > self.head:
            raise ServiceError("invalid_event_cursor", 422)
        if self.clients >= MAX_CLIENTS:
            raise ServiceError("client_capacity_exceeded", 429)

    async def subscribe(self, after: int) -> AsyncGenerator[bytes]:
        if self.clients >= MAX_CLIENTS:
            yield self.encode("error", {"code": "client_capacity_exceeded"}, None)
            return
        self.clients += 1
        try:
            while True:
                if after < self.first_cursor:
                    self.pressure += 1
                    yield self.encode("error", {"code": "resync_required"}, None)
                    return
                while after < self.head:
                    if after < self.first_cursor:
                        break
                    record = self.events[after - self.first_cursor]
                    after = record.id
                    yield record.message
                if self.closed:
                    return
                if after < self.head:
                    continue
                self.changed.clear()
                try:
                    await asyncio.wait_for(self.changed.wait(), HEARTBEAT_SECONDS)
                except TimeoutError:
                    yield self.encode("heartbeat", {}, None)
        finally:
            self.clients -= 1
            self.disconnects += 1


@dataclass(slots=True)
class Playback:
    cursor: Cursor
    drift: Drift
    incidents: OrderedDict[int, Alarm]
    finalized_count: int = 0

    def retain(self, alarm: Alarm) -> None:
        self.incidents[alarm.id] = alarm
        if len(self.incidents) > HISTORY:
            self.incidents.popitem(last=False)

    def advance(self) -> Frame | None:
        frame = self.cursor.advance()
        if frame is not None:
            self.drift.update(frame.scored)
            if self.cursor.alarm.pending is not None:
                self.retain(self.cursor.alarm.pending)
            for alarm in frame.incidents:
                self.finalized_count += alarm.state == "finalized"
                self.retain(alarm)
        return frame


@dataclass(frozen=True, slots=True)
class Checkpoint:
    cursor: CursorState
    drift: Drift
    incidents: OrderedDict[int, Alarm]
    finalized_count: int


class Checkpoints:
    """Session-local FIFO. Stage writes on a private copy until seek commits."""

    def __init__(self) -> None:
        self.blocks: OrderedDict[int, Checkpoint] = OrderedDict()
        self.buffered: OrderedDict[int, Checkpoint] = OrderedDict()

    def fork(self) -> "Checkpoints":
        staged = Checkpoints()
        staged.blocks = self.blocks.copy()
        staged.buffered = self.buffered.copy()
        return staged

    def nearest(self, target: int, clock: int | None) -> Checkpoint | None:
        # The first clock match may precede a duplicate or a regression.
        return max(
            (
                point
                for cache in (self.blocks, self.buffered)
                for pos, point in cache.items()
                if (pos <= target if clock is None else point.cursor.max_clock < clock)
            ),
            key=lambda point: point.cursor.position,
            default=None,
        )

    def capture(self, playback: Playback, *, destination: bool = False) -> None:
        cursor = playback.cursor
        if not cursor.position or cursor.failures:
            return
        if cursor.pending:
            if not destination:
                return
            cache, limit = self.buffered, BUFFERED_CHECKPOINTS
        else:
            cache, limit = self.blocks, BLOCK_CHECKPOINTS
        pos = cursor.position
        if pos in self.blocks or pos in self.buffered:
            return
        if any(row.reason in ("inference_failed", "non_finite_score") for row in cursor.pending):
            return
        point = Checkpoint(
            cursor.checkpoint(),
            playback.drift.clone(),
            playback.incidents.copy(),
            playback.finalized_count,
        )
        if len(cache) >= limit:
            cache.popitem(last=False)
        cache[pos] = point


@dataclass(frozen=True)
class OpenSession:
    dataset: DatasetKind
    run: str | None = None
    detector: DetectorId | None = None
    partition: PartitionName = "test"
    device: Device = "cpu"
    speed: PlaybackSpeed = "1x"
    gap_policy: GapPolicy = "preserve"
    scenario: Scenario | None = None


class Session:
    def __init__(
        self,
        loaded: Loaded,
        spec: OpenSession,
        profile: Reference | None,
        work: ThreadPoolExecutor,
        stop_signal: Event,
    ) -> None:
        self.id = uuid4().hex
        self.loaded, self.spec, self.profile, self.work = loaded, spec, profile, work
        self.status: Status = "paused"
        self.speed = spec.speed
        # Loaded, spec and the drift reference are fixed for this session.
        self.checkpoints = Checkpoints()
        self.playback = self.fresh()
        self.journal = Journal(self.id)
        self.lock = asyncio.Lock()
        self.wake = asyncio.Event()
        self.task: asyncio.Task[None] | None = None
        self.cancelled = stop_signal
        self.created = monotonic()
        self.generation = 1
        self.sequence = 0
        self.rows_delivered = 0
        self.processing_seconds = 0.0
        self.last_seek_seconds: float | None = None
        self.problem: str | None = None
        self.rate = -float("inf")
        self.quality: Counter[str] = Counter()
        self.frame_digest = hashlib.sha256()
        self.last_frame: dict[str, object] | None = None
        self.terminal = False

    def fresh(self, point: Checkpoint | None = None) -> Playback:
        return Playback(
            Cursor(
                self.loaded,
                self.spec.partition,
                self.spec.scenario,
                state=point.cursor if point else None,
            ),
            point.drift.clone() if point else Drift(self.profile),
            point.incidents.copy() if point else OrderedDict(),
            point.finalized_count if point else 0,
        )

    async def call[T](self, work: Callable[[], T]) -> T:
        return await asyncio.get_running_loop().run_in_executor(self.work, work)

    def snapshot(self) -> dict[str, object]:
        cursor = self.playback.cursor
        return {
            "id": self.id,
            "dataset": self.spec.dataset,
            "run": self.loaded.run,
            "detector": self.loaded.model.kind.value,
            "partition": self.spec.partition,
            "device": self.spec.device,
            "speed": self.speed,
            "gap_policy": self.spec.gap_policy,
            "status": self.status,
            "position": cursor.position,
            "generation": self.generation,
            "sequence": self.sequence,
            "clock_s": cursor.clock,
            "error": self.problem,
            "frame": self.last_frame,
            "event_cursor": self.journal.head,
            "earliest_event_cursor": self.journal.first_cursor,
            "scenario": self.spec.scenario.model_dump(mode="json") if self.spec.scenario else None,
            "diagnostics": {
                "uptime_seconds": monotonic() - self.created,
                "scored_rows": cursor.scored,
                "unscorable_rows": cursor.unscorable,
                "inference_failures": cursor.failures,
                "incidents": cursor.alarm.count,
                "finalized_incidents": self.playback.finalized_count,
                "journal_size": len(self.journal.events),
                "journal_peak": self.journal.peak,
                "sse_clients": self.journal.clients,
                "backpressure_events": self.journal.pressure,
                "client_disconnects": self.journal.disconnects,
                "last_seek_seconds": self.last_seek_seconds,
                "delivered_rows": self.rows_delivered,
                "processing_seconds": self.processing_seconds,
                "processing_rows_per_second": (
                    self.rows_delivered / self.processing_seconds
                    if self.processing_seconds
                    else None
                ),
                "mean_processing_ms": (
                    1000 * self.processing_seconds / self.rows_delivered
                    if self.rows_delivered
                    else None
                ),
                "logical_delivery_sha256": self.frame_digest.hexdigest(),
                "quality_counts": dict(self.quality),
                "drift": self.playback.drift.summary(),
            },
        }

    def update_status(self) -> None:
        self.journal.publish(
            "session_status",
            {
                "status": self.status,
                "position": self.playback.cursor.position,
                "generation": self.generation,
                "speed": self.speed,
            },
        )
        self.wake.set()

    def alarm_event(self, alarm: Alarm) -> None:
        self.journal.publish(
            "incident_finalized" if alarm.state == "finalized" else "incident",
            {
                **asdict(alarm),
                "generation": self.generation,
            },
        )

    def payload(self, frame: Frame) -> dict[str, object]:
        row = frame.scored
        return {
            **telemetry_snapshot(row, self.spec.dataset == "metropt3"),
            "session_id": self.id,
            "sequence": self.sequence,
            "position": frame.index,
            "generation": self.generation,
            "delta_seconds": frame.delta_seconds,
            "gap": frame.gap,
            "detector": self.loaded.model.kind.value,
            "model_run": self.loaded.run,
            "model_artifact_sha256": self.model_digest(),
            "score": row.score,
            "score_unavailable_reason": row.reason,
            "threshold": self.loaded.threshold,
            "incident_state": frame.incident_state,
            "attribution": (
                dict(zip(attribution_names(self.loaded.model.kind), row.attribution, strict=True))
                if row.attribution is not None
                else None
            ),
        }

    def model_digest(self) -> str:
        hashes = self.loaded.artifacts
        return (hashes.get("metadata") or hashes["model.json"]).sha256

    def emit(self, frame: Frame) -> None:
        self.sequence += 1
        self.rows_delivered += 1
        self.last_frame = payload = self.payload(frame)
        logical = {
            k: v for k, v in payload.items() if k not in ("session_id", "sequence", "generation")
        }
        self.frame_digest.update(json.dumps(logical, sort_keys=True, allow_nan=False).encode())
        self.journal.publish("telemetry", payload)
        feature = frame.scored.feature
        reasons = []
        if frame.scored.observation.measurement_reason is not None:
            reasons.append(frame.scored.observation.measurement_reason)
        if frame.gap:
            reasons.append("telemetry_gap")
        if frame.scored.observation.acquisition_clock_regression:
            reasons.append("acquisition_clock_regression")
        if feature.reason in (
            "duplicate_clock",
            "clock_regression",
            "source_reordering",
            "numerical_domain",
        ):
            reasons.append(feature.reason)
        if feature.flatline_mask:
            reasons.append("flatline_suspected")
        if reasons:
            self.quality.update(reasons)
            self.journal.publish(
                "data_quality",
                {
                    "position": frame.index,
                    "source_row": feature.source_row,
                    "reasons": reasons,
                    "flatline_mask": feature.flatline_mask,
                    "gap": frame.gap,
                },
            )
        if frame.scored.reason in ("inference_failed", "non_finite_score"):
            self.problem = frame.scored.reason
            self.journal.publish("error", {"code": self.problem, "position": frame.index})
        if (
            frame.scored.score is not None
            and self.loaded.threshold is not None
            and frame.scored.score > self.loaded.threshold
        ):
            self.journal.publish(
                "anomaly_score",
                {
                    "position": frame.index,
                    "score": frame.scored.score,
                    "threshold": self.loaded.threshold,
                },
            )
        for alarm in frame.incidents:
            self.alarm_event(alarm)
        if frame.index % DRIFT_INTERVAL == 0:
            self.journal.publish("drift", self.playback.drift.summary())

    async def advance(self, count: int) -> None:
        def pull() -> list[Frame | None]:
            frames = []
            for _ in range(count):
                if self.cancelled.is_set():
                    break
                frame = self.playback.advance()
                frames.append(frame)
                if frame is None:
                    break
                self.checkpoints.capture(self.playback)
            return frames

        started = perf_counter()
        for frame in await self.call(pull):
            if frame is None:
                self.finish("completed")
                self.journal.publish(
                    "replay_completion", {"position": self.playback.cursor.position}
                )
                break
            self.emit(frame)
        self.processing_seconds += perf_counter() - started

    def finish(self, status: Status) -> None:
        self.status = status
        cursor = self.playback.cursor
        for alarm in cursor.finished or cursor.alarm.finish():
            if self.playback.incidents.get(alarm.id) != alarm:
                self.playback.finalized_count += 1
                self.playback.retain(alarm)
                self.alarm_event(alarm)
        self.update_status()

    async def drive(self) -> None:
        due = monotonic()
        try:
            while not self.cancelled.is_set():
                async with self.lock:
                    if self.status != "running":
                        return
                    if monotonic() - self.created > MAX_REPLAY_SECONDS:
                        self.problem = "session_expired"
                        self.finish("stopped")
                        await self.call(self.playback.cursor.close)
                        return
                    if self.speed == "unpaced":
                        await self.advance(WORK_ROWS)
                        row = None
                        wait = 0.0
                    else:
                        row = await self.call(self.playback.cursor.peek)
                        clock = self.playback.cursor.clock
                        delta = (
                            None if row is None or clock is None else row.observation.clock - clock
                        )
                        wait = delay(
                            delta,
                            self.speed,
                            delta is not None and delta > self.loaded.gap_seconds,
                            self.spec.gap_policy,
                        )
                    self.wake.clear()
                if self.speed == "unpaced":
                    await asyncio.sleep(0)
                    continue
                due += wait
                try:
                    await asyncio.wait_for(self.wake.wait(), max(0.0, due - monotonic()))
                except TimeoutError:
                    pass
                else:
                    due = monotonic()
                    continue
                async with self.lock:
                    if self.status == "running" and self.playback.cursor.next_row is row:
                        await self.advance(1)
        except (DatasetError, OSError, RuntimeError, ValueError):
            self.problem = "replay_failed"
            self.journal.publish("error", {"code": self.problem})
            self.finish("degraded")
            await self.call(self.playback.cursor.close)
            LOG.warning(
                "replay_failed session=%s position=%d", self.id, self.playback.cursor.position
            )

    async def control(
        self,
        action: Action,
        *,
        position: int | None = None,
        clock: int | None = None,
        speed: PlaybackSpeed | None = None,
    ) -> None:
        if action in ("seek", "restart"):
            if position is None and clock is None and action == "seek":
                raise ServiceError("seek_position_required", 422)
            await self.seek(position or 0, speed, clock=clock)
            return
        async with self.lock:
            if self.terminal:
                raise ServiceError("session_closed", 404)
            if self.status == "seeking":
                raise ServiceError("operation_in_progress")
            if action == "stop":
                self.finish("stopped")
                await self.call(self.playback.cursor.close)
            elif action == "pause":
                if self.status == "running":
                    self.status = "paused"
            elif action == "step":
                if self.status != "paused":
                    raise ServiceError("step_requires_paused_session")
                try:
                    await self.advance(1)
                except (DatasetError, RuntimeError, OSError, ValueError):
                    self.problem = "replay_failed"
                    self.finish("degraded")
                    await self.call(self.playback.cursor.close)
                    raise ServiceError("replay_failed") from None
            else:
                if self.status not in ("paused", "running"):
                    raise ServiceError("restart_required")
                self.status = "running"
                if self.task is None or self.task.done():
                    self.task = asyncio.create_task(self.drive())
            if speed is not None:
                self.speed = speed
            self.update_status()

    async def seek(
        self, target: int, speed: PlaybackSpeed | None = None, *, clock: int | None = None
    ) -> None:
        started = perf_counter()
        if not 0 <= target <= MAX_REPLAY_ROWS:
            raise ServiceError("seek_out_of_bounds", 422)
        async with self.lock:
            if self.terminal:
                raise ServiceError("session_closed", 404)
            if self.status == "seeking":
                raise ServiceError("operation_in_progress")
            if monotonic() - self.rate < 1.0:
                raise ServiceError("operation_rate_limited", 429)
            self.rate = monotonic()
            prior = self.status
            self.status = "seeking"
            self.update_status()

        staged = self.checkpoints.fork()
        interrupted = Event()

        def check() -> None:
            if (
                interrupted.is_set()
                or self.cancelled.is_set()
                or perf_counter() - started > SEEK_DEADLINE
            ):
                raise ServiceError("seek_cancelled_or_expired")

        def reconstruct() -> Playback:
            check()
            replacement = self.fresh(staged.nearest(target, clock))
            cursor = replacement.cursor
            try:
                while clock is not None or cursor.position < target:
                    if cursor.position % WORK_ROWS == 0:
                        check()
                    if clock is not None:
                        upcoming = cursor.peek()
                        if upcoming is not None and upcoming.observation.clock >= clock:
                            break
                    if replacement.advance() is None:
                        raise ServiceError("seek_out_of_bounds", 422)
                    staged.capture(replacement)
                staged.capture(replacement, destination=True)
                check()
                return replacement
            except BaseException:
                cursor.close()
                raise

        def retire(cursor: Cursor) -> None:
            try:
                cursor.close()
            except Exception:
                LOG.warning("reader_close_failed session=%s", self.id)

        future = asyncio.ensure_future(self.call(reconstruct))
        try:
            replacement = await asyncio.shield(future)
            async with self.lock:
                if self.terminal:
                    raise ServiceError("session_closed", 404)
                check()
                # No suspension between retiring the old reader and committing the new state.
                # Queue cleanup before any subsequent reads on the single replay worker.
                self.work.submit(retire, self.playback.cursor)
                self.playback, self.checkpoints = replacement, staged
                self.generation += 1
                self.frame_digest = hashlib.sha256()
                self.last_frame = None
                self.quality.clear()
                self.problem = None
                self.last_seek_seconds = perf_counter() - started
                self.status = "paused"
                if speed is not None:
                    self.speed = speed
                self.update_status()
        except (asyncio.CancelledError, Exception) as error:
            interrupted.set()
            try:
                discarded = await future
                await self.call(lambda: retire(discarded.cursor))
            except Exception:
                pass
            async with self.lock:
                if not self.terminal:
                    if isinstance(error, asyncio.CancelledError):
                        self.problem = "seek_cancelled"
                    else:
                        self.problem = (
                            error.code if isinstance(error, ServiceError) else "seek_failed"
                        )
                    self.status = "paused" if prior == "running" else prior
                    self.update_status()
            if isinstance(error, (asyncio.CancelledError, ServiceError)):
                raise
            raise ServiceError("seek_failed") from None

    async def close(self) -> None:
        self.cancelled.set()
        async with self.lock:
            self.terminal = True
            self.finish("stopped")
            self.journal.closed = True
            self.journal.changed.set()
            await self.call(self.playback.cursor.close)
        if self.task is not None:
            await self.task


class Service:
    def __init__(self, registry: Registry) -> None:
        self.registry = registry
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="machinarch-replay")
        self.session: Session | None = None
        self.pending = False
        self.closed = False
        self.cancelled = Event()

    async def create(self, spec: OpenSession) -> Session:
        if self.session is not None or self.pending or self.closed:
            raise ServiceError("session_capacity_exceeded", 429)
        if spec.scenario is not None and spec.dataset != "synthetic":
            raise ServiceError("scenario_requires_synthetic", 422)
        self.pending = True
        self.cancelled = Event()
        signal = self.cancelled

        def load() -> tuple[Loaded, Reference]:
            loaded = self.registry.load(spec.dataset, spec.run, spec.detector, spec.device)
            return loaded, reference(loaded, self.registry.work_root, signal.is_set)

        future = asyncio.get_running_loop().run_in_executor(self.worker, load)
        try:
            loaded, profile = await asyncio.shield(future)
            if self.closed:
                raise ServiceError("service_closed")
            self.session = Session(loaded, spec, profile, self.worker, self.cancelled)
            self.session.update_status()
            return self.session
        except asyncio.CancelledError:
            self.cancelled.set()
            try:
                await future
            except (DatasetError, OSError, RuntimeError, ValueError):
                pass
            raise
        finally:
            self.pending = False

    def get(self, identity: str) -> Session:
        current = self.session
        if current is None or current.id != identity or current.terminal:
            raise ServiceError("session_not_found", 404)
        return current

    async def delete(self, identity: str) -> None:
        current = self.get(identity)
        await current.close()
        self.session = None

    async def expire(self) -> None:
        while True:
            await asyncio.sleep(1)
            current = self.session
            if current is not None and monotonic() - current.created >= MAX_REPLAY_SECONDS:
                await self.delete(current.id)

    async def close(self) -> None:
        self.closed = True
        self.cancelled.set()
        if self.session is not None:
            await self.session.close()
            self.session = None
        await asyncio.to_thread(self.worker.shutdown)

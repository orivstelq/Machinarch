"""Shared scoring, causal replay and deterministic prefix reconstruction."""

from collections import deque
from collections.abc import Generator
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import batched, islice
from math import isfinite
from typing import Literal, cast

import numpy as np

from machinarch.learning.detectors import DetectorId
from machinarch.learning.features import ANALOG, FEATURES, Feature, FeatureEngine, Observation
from machinarch.learning.pipeline import PartitionStream, _score_batch, score_batch_rows
from machinarch.neural.model import NeuralModel
from machinarch.streaming.alarms import Alarm, AlarmState, IncidentMachine
from machinarch.streaming.registry import Loaded, PartitionName
from machinarch.telemetry.acquire import DatasetError
from machinarch.telemetry.metropt import CHANNEL_NAMES, CHANNELS, Quality
from machinarch.telemetry.synthetic import Scenario, generate

MAX_REPLAY_ROWS = 2_000_000
MAX_REPLAY_SECONDS = 6 * 60 * 60
EPOCH = datetime(1970, 1, 1)


def source_time(clock: int, local: bool) -> str:
    value = EPOCH + timedelta(seconds=clock)
    return (value if local else value.replace(tzinfo=UTC)).isoformat()


def fault_observations(scenario: Scenario) -> Generator[Observation]:
    records = generate(scenario)
    next(records)
    prior: int | None = None
    for ordinal, record in enumerate(records, 1):
        clock = int(datetime.fromisoformat(cast(str, record["timestamp"])).timestamp())
        measurements = cast(dict[str, float | None], record["measurements"])
        codes: list[int] = []
        values: list[float | None] = []
        for channel in CHANNELS:
            value = measurements[channel.name]
            code: Quality = Quality.VALID
            if value is None:
                code = Quality.MISSING
            elif not isfinite(value):
                code = Quality.NON_FINITE
            elif channel.kind == "digital" and value not in (0, 1):
                code = Quality.INVALID_DIGITAL
            codes.append(code)
            values.append(value if code == Quality.VALID else None)
        reason = None
        if any(code > Quality.MISSING for code in codes[:9]):
            reason = "invalid_measurement"
        elif Quality.MISSING in codes[:9]:
            reason = "missing_measurement"
        yield Observation(
            ordinal,
            clock,
            tuple(values[:7]),
            values[7],
            values[8],
            reason,
            cast(str, record["timestamp"]),
            tuple(values),
            tuple(codes),
            prior is not None and clock < prior,
        )
        prior = clock


@dataclass(frozen=True, slots=True)
class Scored:
    observation: Observation
    feature: Feature
    score: float | None
    reason: str | None
    attribution: tuple[float, ...] | None


@dataclass(frozen=True, slots=True)
class Frame:
    index: int
    scored: Scored
    delta_seconds: int | None
    gap: bool
    incident_state: AlarmState
    incidents: tuple[Alarm, ...]


def feature_pairs(
    stream: PartitionStream,
    scenario: Scenario | None,
    offset: int,
    after: tuple[int, int] | None,
) -> Generator[tuple[Observation, Feature]]:
    if scenario is not None:
        # Offset counts acquisition records, including duplicates, never clock ticks.
        for observation in islice(fault_observations(scenario), offset, None):
            yield observation, stream.engine.update(observation)
    elif after is None:
        yield from stream.pairs()
    elif stream.data.dataset == "synthetic":
        yield from stream.pairs(islice(stream.data.partition(stream.phase), offset, None))
    else:
        yield from stream.pairs(stream.data.metropt_partition(stream.phase, after))


def _block_size(loaded: Loaded, batch_rows: int | None) -> int:
    canonical = score_batch_rows(loaded.data.limits)
    bound = canonical if batch_rows is None else batch_rows
    if not 1 <= bound <= canonical:
        raise DatasetError("inference row batch exceeds frozen resource limits")
    return bound


def score_rows(
    loaded: Loaded,
    phase: PartitionName,
    *,
    scenario: Scenario | None = None,
    batch_rows: int | None = None,
    attribution: bool = True,
) -> Generator[Scored]:
    stream = PartitionStream(
        loaded.data, phase, loaded.cadence, temporal=isinstance(loaded.model, NeuralModel)
    )
    yield from _score_rows(loaded, stream, scenario, _block_size(loaded, batch_rows), attribution)


def _score_rows(
    loaded: Loaded,
    stream: PartitionStream,
    scenario: Scenario | None,
    bound: int,
    attribution: bool,
    offset: int = 0,
    after: tuple[int, int] | None = None,
) -> Generator[Scored]:
    model = loaded.model
    model.reset()
    pairs = feature_pairs(stream, scenario, offset, after)
    try:
        for group in batched(pairs, bound):
            features = tuple(feature for _, feature in group)
            components: dict[int, tuple[float, ...]] = {}
            failed = False
            try:
                if isinstance(model, NeuralModel):
                    numeric = model.score_windows(features, components if attribution else None)
                else:
                    details: dict[DetectorId, dict[int, tuple[float, ...]]] = {}
                    numeric = _score_batch(features, [model], details if attribution else None)[
                        model.kind
                    ]
                    components = details.get(model.kind, {})
            except (RuntimeError, DatasetError, FloatingPointError, OverflowError):
                failed = True
                numeric = np.full(len(group), np.nan)
            for index, (obs, feature) in enumerate(group):
                value = float(numeric[index])
                contribution = components.get(index)
                if not isfinite(value) or (
                    contribution is not None and not all(map(isfinite, contribution))
                ):
                    reason = feature.reason
                    if reason is None:
                        reason = (
                            "unsupported_regime"
                            if feature.regime not in model.samples
                            else "inference_failed"
                            if failed
                            else "non_finite_score"
                        )
                    yield Scored(obs, feature, None, reason, None)
                else:
                    yield Scored(obs, feature, value, None, contribution)
    finally:
        pairs.close()


def attribution_names(kind: DetectorId) -> tuple[str, ...]:
    if kind is DetectorId.FOREST:
        return ()
    return ANALOG if kind in (DetectorId.TCN, DetectorId.EWMA) else FEATURES


@dataclass(frozen=True, slots=True)
class CursorState:
    position: int
    clock: int
    max_clock: int
    scored: int
    unscorable: int
    alarm: IncidentMachine
    # Feature state and the reader key belong to the END of the scored block.
    engine: FeatureEngine
    after: tuple[int, int]
    pending: tuple[Scored, ...]


class Cursor:
    def __init__(
        self,
        loaded: Loaded,
        phase: PartitionName = "test",
        scenario: Scenario | None = None,
        batch_rows: int | None = None,
        *,
        attribution: bool = True,
        state: CursorState | None = None,
    ) -> None:
        if scenario is not None and loaded.data.dataset != "synthetic":
            raise DatasetError("fault injection is restricted to separate synthetic replay")
        self.stream = PartitionStream(
            loaded.data, phase, loaded.cadence, temporal=isinstance(loaded.model, NeuralModel)
        )
        self.bound = _block_size(loaded, batch_rows)
        self.pending: deque[Scored] = deque()
        self.alarm = IncidentMachine(loaded.threshold, loaded.policy, loaded.gap_seconds)
        self.position = self.scored = self.unscorable = self.failures = 0
        self.clock: int | None = None
        self.max_clock: int | None = None
        self.after: tuple[int, int] | None = None
        self.exhausted = False
        self.finished: tuple[Alarm, ...] = ()
        if state is not None:
            self.position, self.clock, self.max_clock = state.position, state.clock, state.max_clock
            self.scored, self.unscorable = state.scored, state.unscorable
            self.alarm = deepcopy(state.alarm)
            self.stream.engine = deepcopy(state.engine)
            self.after = state.after
            self.pending.extend(state.pending)
        self.iterator = _score_rows(
            loaded,
            self.stream,
            scenario,
            self.bound,
            attribution,
            self.position + len(self.pending),
            self.after,
        )

    def checkpoint(self) -> CursorState:
        assert self.clock is not None and self.max_clock is not None and self.after is not None
        # Scored records are frozen. Make their only mutable members read-only before sharing.
        for row in self.pending:
            feature = row.feature
            for vector in (feature.values, feature.ewma_residual, feature.window):
                if vector is not None:
                    vector.flags.writeable = False
        return CursorState(
            self.position,
            self.clock,
            self.max_clock,
            self.scored,
            self.unscorable,
            deepcopy(self.alarm),
            deepcopy(self.stream.engine),
            self.after,
            tuple(self.pending),
        )

    @property
    def next_row(self) -> Scored | None:
        return self.pending[0] if self.pending else None

    def peek(self) -> Scored | None:
        if not self.pending and not self.exhausted:
            self.pending.extend(islice(self.iterator, self.bound))
            if self.pending:
                last = self.pending[-1].observation
                self.after = last.clock, last.source_row
            else:
                self.exhausted = True
        return self.next_row

    def advance(self) -> Frame | None:
        row = self.peek()
        if row is None:
            self.finished = self.alarm.finish() or self.finished
            return None
        if self.position >= MAX_REPLAY_ROWS:
            raise DatasetError("replay row budget exhausted")
        self.position += 1
        self.pending.popleft()
        clock = row.observation.clock
        delta = None if self.clock is None else clock - self.clock
        self.clock = clock
        if self.max_clock is None or clock > self.max_clock:
            self.max_clock = clock
        self.scored += row.score is not None
        self.unscorable += row.score is None
        self.failures += row.reason in ("inference_failed", "non_finite_score")
        incidents = self.alarm.update(clock, row.observation.source_row, row.score)
        return Frame(
            self.position,
            row,
            delta,
            delta is not None and delta > self.alarm.gap_seconds,
            self.alarm.state,
            incidents,
        )

    def close(self) -> None:
        self.iterator.close()
        self.pending.clear()


def scored_columns(row: Scored) -> tuple[object, ...]:
    from machinarch.learning.pipeline import REGIME_CODES

    feature = row.feature
    return (
        feature.source_row,
        feature.clock,
        REGIME_CODES[feature.regime.value],
        feature.flatline_mask,
        feature.reason,
        row.score,
        row.reason,
    )


def telemetry_snapshot(row: Scored, source_local: bool) -> dict[str, object]:
    item = row.observation
    values = item.measurements or (*item.analog, item.comp, item.outlet)
    codes = item.quality_codes or tuple(
        int(Quality.MISSING if value is None else Quality.VALID) for value in values
    )
    return {
        "clock_s": item.clock,
        "source_timestamp": item.source_timestamp or source_time(item.clock, source_local),
        "clock_basis": "source_local" if source_local else "synthetic_utc",
        "source_row": item.source_row,
        "acquisition_clock_regression": item.acquisition_clock_regression,
        "measurements": dict(zip(CHANNEL_NAMES[: len(values)], values, strict=True)),
        "quality_codes": dict(zip(CHANNEL_NAMES[: len(codes)], codes, strict=True)),
        "measurement_reason": item.measurement_reason,
        "regime": row.feature.regime.value,
        "flatline_mask": row.feature.flatline_mask,
        "feature_reason": row.feature.reason,
    }


PlaybackSpeed = Literal["1x", "10x", "100x", "unpaced"]
GapPolicy = Literal["preserve", "compress"]
PLAYBACK_RATES: dict[PlaybackSpeed, int] = {"1x": 1, "10x": 10, "100x": 100, "unpaced": 0}


def delay(delta: int | None, speed: PlaybackSpeed, gap: bool, policy: GapPolicy) -> float:
    rate = PLAYBACK_RATES[speed]
    if not rate or delta is None or delta <= 0:
        return 0.0
    return (min(delta, 1) if gap and policy == "compress" else delta) / rate

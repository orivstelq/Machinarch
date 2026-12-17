"""Bounded partition reads, training sampling, and batch scoring."""

import hashlib
import os
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import Annotated, cast
from typing import Protocol as Interface

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, JsonValue

from machinarch.config import ResourceLimits
from machinarch.learning.artifacts import SHA
from machinarch.learning.detectors import DetectorId, Model, Numeric
from machinarch.learning.features import (
    ANALOG,
    FEATURES,
    STABLE,
    Feature,
    FeatureEngine,
    Observation,
)
from machinarch.learning.protocol import DatasetKind, Partition, Protocol, training_cadence
from machinarch.learning.synthetic import observations
from machinarch.telemetry.acquire import (
    DatasetError,
    FileDigest,
    Manifest,
    Provenance,
    hash_file,
    verify_raw,
)
from machinarch.telemetry.metropt import Regime
from machinarch.telemetry.storage import Normalized, iter_replay, open_normalized

os.environ.setdefault("POLARS_MAX_THREADS", "1")
import polars as pl  # noqa: E402

MAX_ROWS = 2_000_000
MAX_SCORE_PARTS = 2048
MAX_SCORE_PART_BYTES = 8 * 1024**2
MAX_SCORE_BYTES = 256 * 1024**2
BASE = ("source_row", "clock_s", "regime", "flatline_mask", "feature_reason")


@dataclass(frozen=True)
class Data:
    dataset: DatasetKind
    protocol: Protocol
    limits: ResourceLimits
    directory: Path | None = None
    manifest: Normalized | None = None
    provenance: Provenance | None = None

    @classmethod
    def open(
        cls, dataset: DatasetKind, protocol: Protocol, limits: ResourceLimits, root: Path
    ) -> "Data":
        if dataset == "synthetic":
            return cls(dataset, protocol, limits)
        raw = verify_raw(root)
        folder, manifest = open_normalized(root)
        if manifest.source != raw.csv or manifest.timezone is not None:
            raise DatasetError(
                "M2 requires the verified MetroPT-3 artifact with unoffset source clocks"
            )
        return cls(dataset, protocol, limits, folder, manifest, raw)

    @property
    def identity(self) -> str:
        if self.manifest is not None:
            return self.manifest.replay_sha256
        from machinarch.learning.protocol import PROTOCOL_SHA256

        return PROTOCOL_SHA256

    def partition(self, phase: Partition) -> Iterator[Observation]:
        if self.dataset == "synthetic":
            yield from observations(self.protocol, phase)
            return
        yield from self.metropt_partition(phase)

    def metropt_partition(
        self, phase: Partition, after: tuple[int, int] | None = None
    ) -> Iterator[Observation]:
        """Resume in verified (clock, source row) order, including ties across parts."""
        assert self.manifest is not None and self.directory is not None
        first, last = self.protocol.metropt3.bounds(phase)
        lower = first if after is None else after[0]
        parts = [
            part
            for part in self.manifest.parts
            if part.first_clock_s < last and part.last_clock_s >= lower
        ]
        for batch in iter_replay(self.directory, parts, self.limits):
            for row in batch:
                clock = cast(int, row[3])
                if after is not None:
                    key = clock, cast(int, row[0])
                    if key == after:
                        after = None
                    elif key > after:
                        raise DatasetError("missing replay boundary")
                    continue
                if first <= clock < last:
                    yield Observation.from_replay(row)
        if after is not None:
            raise DatasetError("missing replay boundary")


class PartitionRecord(Manifest):
    phase: Partition
    start_clock_s: int
    end_clock_s: int
    post_embargo_clock_s: int
    first_observed_clock_s: int
    last_observed_clock_s: int
    first_source_row: int
    last_source_row: int
    rows: Annotated[int, Field(ge=1, le=MAX_ROWS)]
    eligible: Annotated[int, Field(ge=0, le=MAX_ROWS)]
    ineligible: dict[str, int]
    regimes: dict[str, int]
    eligible_by_regime: dict[str, int]
    rows_with_flatline_suspicion: int
    logical_input_sha256: SHA


class PartitionStream:
    def __init__(
        self, data: Data, phase: Partition, cadence: int, *, temporal: bool = False
    ) -> None:
        protocol = data.protocol
        self.data, self.phase = data, phase
        self.begin, self.end = protocol.split(data.dataset).bounds(phase)
        self.active = self.begin + (protocol.embargo_seconds if phase != "train" else 0)
        self.engine = FeatureEngine(
            protocol.window_rows,
            cadence,
            protocol.gap_factor,
            protocol.ewma_alpha,
            protocol.flatline_after,
            temporal=temporal,
        )
        self.digest = hashlib.sha256()
        self.rows = self.eligible = self.flagged = 0
        self.reasons: Counter[str] = Counter()
        self.regimes: Counter[str] = Counter()
        self.by_regime: Counter[str] = Counter()
        self.first = self.last = 0
        self.first_clock = self.last_clock = 0

    def __iter__(self) -> Iterator[Feature]:
        for _, feature in self.pairs():
            yield feature

    def pairs(
        self, source: Iterable[Observation] | None = None
    ) -> Iterator[tuple[Observation, Feature]]:
        if source is None:
            source = self.data.partition(self.phase)
        for obs in source:
            self.rows += 1
            if self.rows > MAX_ROWS:
                raise DatasetError("partition exceeds row budget")
            if self.rows == 1:
                self.first = obs.source_row
                self.first_clock = obs.clock
            self.last = obs.source_row
            self.last_clock = obs.clock
            self.digest.update(obs.logical())
            if obs.clock < self.active:
                row = Feature(obs.source_row, obs.clock, Regime.UNKNOWN, 0, None, None, "embargo")
            else:
                row = self.engine.update(obs)
            self.flagged += bool(row.flatline_mask)
            self.regimes[row.regime.value] += 1
            if row.reason is None:
                self.eligible += 1
                self.by_regime[row.regime.value] += 1
            else:
                self.reasons[row.reason] += 1
            yield obs, row

    def record(self) -> PartitionRecord:
        if not self.rows:
            raise DatasetError(f"partition has no observations: {self.phase}")
        return PartitionRecord(
            phase=self.phase,
            start_clock_s=self.begin,
            end_clock_s=self.end,
            post_embargo_clock_s=self.active,
            first_observed_clock_s=self.first_clock,
            last_observed_clock_s=self.last_clock,
            first_source_row=self.first,
            last_source_row=self.last,
            rows=self.rows,
            eligible=self.eligible,
            ineligible=dict(self.reasons),
            regimes=dict(self.regimes),
            eligible_by_regime=dict(self.by_regime),
            rows_with_flatline_suspicion=self.flagged,
            logical_input_sha256=self.digest.hexdigest(),
        )


class Reservoir:
    def __init__(self, max_rows: int, seed: int) -> None:
        self.features = np.empty((max_rows, len(FEATURES)), dtype=np.float64)
        self.innovations = np.empty((max_rows, len(ANALOG)), dtype=np.float64)
        self.n = 0
        self.random = np.random.default_rng(seed)

    def add(self, feature: Feature) -> None:
        assert feature.values is not None and feature.ewma_residual is not None
        index = self.n if self.n < len(self.features) else int(self.random.integers(self.n + 1))
        self.n += 1
        if index < len(self.features):
            self.features[index] = feature.values
            self.innovations[index] = feature.ewma_residual

    def sample(self) -> tuple[Numeric, Numeric]:
        size = min(self.n, len(self.features))
        return self.features[:size], self.innovations[:size]


def prepare_training(
    data: Data,
) -> tuple[int, PartitionRecord, dict[Regime, tuple[Numeric, Numeric]]]:
    cadence = training_cadence((obs.clock for obs in data.partition("train")), data.protocol)
    stream = PartitionStream(data, "train", cadence)
    reservoirs = {
        regime: Reservoir(data.protocol.max_training_rows_per_regime, data.protocol.seed + index)
        for index, regime in enumerate(STABLE)
    }
    for feature in stream:
        if feature.reason is None:
            reservoirs[feature.regime].add(feature)
    return cadence, stream.record(), {regime: pool.sample() for regime, pool in reservoirs.items()}


class ScorePart(Manifest):
    file: Annotated[str, Field(pattern=r"^scores-[0-9]{5}\.parquet$")]
    digest: FileDigest
    rows: Annotated[int, Field(ge=1, le=16384)]


class ScoringRecord(Manifest):
    version: int = 1
    partition: PartitionRecord
    parts: Annotated[list[ScorePart], Field(min_length=1, max_length=MAX_SCORE_PARTS)]
    logical_score_sha256: SHA
    elapsed_seconds: float
    rows_per_second: float
    peak_process_rss_bytes: int | None


@dataclass
class Scores:
    clocks: NDArray[np.int64]
    regimes: NDArray[np.uint8]
    values: dict[DetectorId, Numeric]


class WindowScorer(Interface):
    @property
    def kind(self) -> DetectorId: ...

    @property
    def samples(self) -> dict[Regime, int]: ...

    def reset(self) -> None: ...

    def score_windows(self, batch: tuple[Feature, ...]) -> Numeric: ...


REGIMES = tuple(Regime)
REGIME_CODES = {regime.value: index for index, regime in enumerate(REGIMES)}


def _score_batch(
    batch: tuple[Feature, ...],
    models: list[Model],
    contributions: dict[DetectorId, dict[int, tuple[float, ...]]] | None = None,
) -> dict[DetectorId, Numeric]:
    scores = {model.kind: np.full(len(batch), np.nan) for model in models}
    groups: dict[Regime, list[int]] = {regime: [] for regime in STABLE}
    for index, item in enumerate(batch):
        if item.reason is None:
            groups[item.regime].append(index)
    for regime, indexes in groups.items():
        if not indexes:
            continue
        features = np.stack([cast(Numeric, batch[index].values) for index in indexes])
        residuals = np.stack([cast(Numeric, batch[index].ewma_residual) for index in indexes])
        ordinals = np.asarray([batch[index].source_row for index in indexes], dtype=np.int64)
        for model in models:
            values, components = model.batch(regime, features, residuals, ordinals)
            if values is not None:
                scores[model.kind][indexes] = np.where(np.isfinite(values), values, np.nan)
            if contributions is not None and components is not None:
                contributions.setdefault(model.kind, {}).update(
                    (idx, tuple(map(float, row)))
                    for idx, row in zip(indexes, components, strict=True)
                )
    return scores


def score_batch_rows(limits: ResourceLimits) -> int:
    return min(limits.max_batch_rows, 8192, limits.max_memory_mib * 32)


def _frame(
    batch: tuple[Feature, ...],
    scores: dict[DetectorId, Numeric],
    models: list[Model | WindowScorer],
) -> pl.DataFrame:
    columns = [
        pl.Series("source_row", [row.source_row for row in batch], dtype=pl.Int64),
        pl.Series("clock_s", [row.clock for row in batch], dtype=pl.Int64),
        pl.Series("regime", [REGIME_CODES[row.regime.value] for row in batch], dtype=pl.UInt8),
        pl.Series("flatline_mask", [row.flatline_mask for row in batch], dtype=pl.UInt8),
        pl.Series("feature_reason", [row.reason for row in batch], dtype=pl.String),
    ]
    for model in models:
        detector = model.kind
        values = scores[detector]
        columns.append(pl.Series(detector.value, values, dtype=pl.Float64, nan_to_null=True))
        columns.append(
            pl.Series(
                f"{detector.value}_reason",
                [
                    None
                    if np.isfinite(value)
                    else batch[i].reason
                    or (
                        "unsupported_regime"
                        if batch[i].regime not in model.samples
                        else "non_finite_score"
                    )
                    for i, value in enumerate(values)
                ],
                dtype=pl.String,
            )
        )
    return pl.DataFrame(columns)


def _digest_frame(
    digest: "hashlib._Hash", dataframe: pl.DataFrame, detectors: list[DetectorId]
) -> None:
    # Canonical fixed-precision scores avoid insignificant BLAS rounding differences across batches.
    # Each row has fixed-width numeric fields. NaN payloads are normalized below.
    dt = np.dtype(
        [
            ("row", "<i8"),
            ("clock", "<i8"),
            ("regime", "u1"),
            ("flat", "u1"),
            *[(detector.value, "<f8") for detector in detectors],
        ]
    )
    records = np.empty(dataframe.height, dtype=dt)
    for field, column in (
        ("row", "source_row"),
        ("clock", "clock_s"),
        ("regime", "regime"),
        ("flat", "flatline_mask"),
    ):
        records[field] = dataframe[column].to_numpy()
    for detector in detectors:
        numeric = dataframe[detector.value].to_numpy()
        records[detector.value] = np.where(
            np.isfinite(numeric), np.round(numeric, 10) + 0.0, np.nan
        )
    digest.update(records.tobytes())


def score_partition(
    data: Data,
    phase: Partition,
    cadence: int,
    models: list[Model],
    folder: Path,
    *,
    temporal: WindowScorer | None = None,
) -> ScoringRecord:
    from machinarch.telemetry.ingest import peak_rss

    if pl.thread_pool_size() > data.limits.max_workers:
        raise DatasetError("Polars thread pool exceeds max_workers")
    folder.mkdir()
    if temporal is not None and models:
        raise DatasetError("temporal scores require their own scoring pass")
    scorers: list[Model | WindowScorer] = [*models] if temporal is None else [temporal]
    for model in scorers:
        model.reset()
    started = time.perf_counter()
    stream = PartitionStream(data, phase, cadence, temporal=temporal is not None)
    parts, size = [], 0
    detectors = [model.kind for model in scorers]
    digest = hashlib.sha256()
    batch_rows = score_batch_rows(data.limits)
    for index, batch in enumerate(batched(stream, batch_rows)):
        if index >= MAX_SCORE_PARTS:
            raise DatasetError("score part budget exhausted")
        score_values = (
            _score_batch(batch, models)
            if temporal is None
            else {temporal.kind: temporal.score_windows(batch)}
        )
        frame = _frame(batch, score_values, scorers)
        _digest_frame(digest, frame, detectors)
        filename = f"scores-{index:05d}.parquet"
        path = folder / filename
        frame.write_parquet(path, compression="zstd")
        content = hash_file(path, MAX_SCORE_PART_BYTES)
        size += content.bytes
        if size > MAX_SCORE_BYTES:
            raise DatasetError("score partition storage budget exceeded")
        parts.append(ScorePart(file=filename, digest=content, rows=len(batch)))
    record = stream.record()
    elapsed = time.perf_counter() - started
    return ScoringRecord(
        partition=record,
        parts=parts,
        logical_score_sha256=digest.hexdigest(),
        elapsed_seconds=elapsed,
        rows_per_second=record.rows / elapsed,
        peak_process_rss_bytes=peak_rss(),
    )


def read_scores(folder: Path, manifest: ScoringRecord, detectors: Iterable[DetectorId]) -> Scores:
    detectors = list(detectors)
    count = manifest.partition.rows
    if (
        sum(part.rows for part in manifest.parts) != count
        or sum(part.digest.bytes for part in manifest.parts) > MAX_SCORE_BYTES
    ):
        raise DatasetError("score manifest exceeds storage allowance or row counts disagree")
    output = Scores(
        np.empty(count, dtype=np.int64),
        np.empty(count, dtype=np.uint8),
        {detector: np.empty(count, dtype=np.float64) for detector in detectors},
    )
    at = 0
    digest = hashlib.sha256()
    expected = [
        *BASE,
        *(item for detector in detectors for item in (detector.value, f"{detector.value}_reason")),
    ]
    types = [
        pl.Int64,
        pl.Int64,
        pl.UInt8,
        pl.UInt8,
        pl.String,
        *(data_type for _ in detectors for data_type in (pl.Float64, pl.String)),
    ]
    for index, part in enumerate(manifest.parts):
        path = folder / part.file
        if (
            part.file != f"scores-{index:05d}.parquet"
            or hash_file(path, MAX_SCORE_PART_BYTES) != part.digest
        ):
            raise DatasetError("score part integrity check failed")
        frame = pl.read_parquet(path)
        if frame.columns != expected or frame.height != part.rows or frame.dtypes != types:
            raise DatasetError("score part schema or row count mismatch")
        _digest_frame(digest, frame, detectors)
        end = at + frame.height
        output.clocks[at:end] = frame["clock_s"].to_numpy()
        output.regimes[at:end] = frame["regime"].to_numpy()
        for detector in output.values:
            output.values[detector][at:end] = frame[detector.value].to_numpy()
        at = end
    if (
        digest.hexdigest() != manifest.logical_score_sha256
        or (np.diff(output.clocks) < 0).any()
        or (output.regimes >= len(REGIMES)).any()
        or any(np.isinf(values).any() for values in output.values.values())
    ):
        raise DatasetError("score data failed logical integrity or validity checks")
    return output


def partition_metrics(
    score: Numeric, scores: Scores, alarms_per_regime: dict[str, int]
) -> dict[str, JsonValue]:
    valid = np.isfinite(score)
    return {
        regime.value: {
            "rows": int(np.count_nonzero(scores.regimes == code)),
            "scored": int(np.count_nonzero((scores.regimes == code) & valid)),
            "unscorable": int(np.count_nonzero((scores.regimes == code) & ~valid)),
            "incidents": alarms_per_regime.get(regime.value, 0),
        }
        for code, regime in enumerate(REGIMES)
    }

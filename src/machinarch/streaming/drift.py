"""Isolated training-derived drift references and bounded advisory PSI."""

import hashlib
from bisect import bisect_right
from collections import Counter, deque
from collections.abc import Callable
from itertools import islice
from math import isfinite, log
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, model_validator

from machinarch.learning.artifacts import SHA
from machinarch.learning.features import NUMERIC_LIMIT, STABLE
from machinarch.streaming.engine import Scored, score_rows
from machinarch.streaming.registry import Loaded
from machinarch.telemetry.acquire import (
    MANIFEST_LIMIT,
    DatasetError,
    FileDigest,
    Manifest,
    hash_file,
    read_manifest,
    registry,
    staging,
    write_manifest,
)
from machinarch.telemetry.metropt import Regime

FEATURES = {"tp3": 1, "oil_temperature": 5, "motor_current": 6}
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
WINDOW = 512
MINIMUM = 64
REFERENCE_LIMIT = 4096
SMOOTHING = 0.5
Finite = Annotated[float, Field(allow_inf_nan=False)]


class Bins(Manifest):
    edges: Annotated[tuple[Finite, ...], Field(max_length=5)]
    count: Annotated[
        tuple[Annotated[int, Field(ge=0, le=REFERENCE_LIMIT)], ...], Field(max_length=6)
    ]
    constant: Finite | None

    @model_validator(mode="after")
    def check(self) -> "Bins":
        expected = 3 if self.constant is not None else len(self.edges) + 1
        if (
            (self.constant is not None and self.edges)
            or tuple(sorted(set(self.edges))) != self.edges
            or len(self.count) != expected
            or not MINIMUM <= sum(self.count) <= REFERENCE_LIMIT
        ):
            raise ValueError("invalid reference bins")
        return self

    def index(self, value: float) -> int:
        if self.constant is not None:
            return 0 if value < self.constant else 1 if value == self.constant else 2
        return bisect_right(self.edges, value)


class Reference(Manifest):
    version: Literal[1] = 1
    binding: SHA
    population: Literal["original_training_partition"] = "original_training_partition"
    reference_input_sha256: SHA
    regimes: Annotated[dict[Regime, dict[str, Bins]], Field(max_length=2)]

    @model_validator(mode="after")
    def check(self) -> "Reference":
        for regime, profile in self.regimes.items():
            if regime not in STABLE or set(profile) != {*FEATURES, "score"}:
                raise ValueError("invalid training reference inventory")
        return self


def _bins(values: list[float]) -> Bins:
    if min(values) == max(values):
        return Bins(edges=(), count=(0, len(values), 0), constant=values[0])
    edges = tuple(sorted({float(x) for x in np.quantile(values, QUANTILES)}))
    counts = Counter(bisect_right(edges, value) for value in values)
    return Bins(edges=edges, count=tuple(counts[i] for i in range(len(edges) + 1)), constant=None)


def _values(row: Scored) -> dict[str, float]:
    values = {
        name: float(value)
        for name, index in FEATURES.items()
        if (value := row.observation.analog[index]) is not None
        and isfinite(value)
        and abs(value) <= NUMERIC_LIMIT
    }
    if row.score is not None:
        values["score"] = row.score
    return values


def reference(
    loaded: Loaded, root: Path, cancelled: Callable[[], bool] = lambda: False
) -> Reference:
    device = str(getattr(loaded.model, "device", "cpu"))
    binding = hashlib.sha256(
        f"{loaded.run_digest.sha256}:{loaded.model.kind}:{loaded.data.identity}:{device}".encode()
    ).hexdigest()
    folder = registry(root / "references" / binding)
    if folder.exists():
        integrity = FileDigest.model_validate_json(read_manifest(folder / "integrity.json"))
        path = folder / "reference.json"
        if hash_file(path, MANIFEST_LIMIT) != integrity:
            raise DatasetError("drift reference integrity mismatch")
        result = Reference.model_validate_json(read_manifest(path))
        if result.binding != binding:
            raise DatasetError("drift reference belongs to another model or dataset")
        return result

    random = np.random.default_rng(1749)
    counts: Counter[Regime] = Counter()
    samples: dict[Regime, list[dict[str, float]]] = {regime: [] for regime in STABLE}
    digest = hashlib.sha256()
    started = perf_counter()
    stream = score_rows(loaded, "train", attribution=False)
    try:
        for index, row in enumerate(stream):
            if index % 256 == 0 and (cancelled() or perf_counter() - started > 180):
                raise DatasetError("training reference derivation cancelled")
            if row.reason in ("inference_failed", "non_finite_score"):
                raise DatasetError("training reference inference failed")
            digest.update(row.observation.logical())
            regime = row.feature.regime
            if row.score is None or regime not in samples:
                continue
            counts[regime] += 1
            reservoir = samples[regime]
            if len(reservoir) < REFERENCE_LIMIT:
                reservoir.append(_values(row))
            else:
                choice = int(random.integers(counts[regime]))
                if choice < REFERENCE_LIMIT:
                    reservoir[choice] = _values(row)
    finally:
        stream.close()
    result = Reference(
        binding=binding,
        reference_input_sha256=digest.hexdigest(),
        regimes={
            regime: {key: _bins([row[key] for row in sample]) for key in (*FEATURES, "score")}
            for regime, sample in samples.items()
            if len(sample) >= MINIMUM
        },
    )
    parent = folder.parent
    if parent.exists() and len(list(islice(parent.iterdir(), 32))) >= 32:
        raise DatasetError("drift reference storage budget exhausted")
    with staging(folder) as stage:
        path = stage / "reference.json"
        write_manifest(path, result)
        write_manifest(stage / "integrity.json", hash_file(path, MANIFEST_LIMIT))
    return result


def psi(expected: Bins, observed: Counter[int], sample_count: int) -> float | None:
    if sample_count < MINIMUM:
        return None
    bins = len(expected.count)
    reference_total = sum(expected.count) + bins * SMOOTHING
    observed_total = sample_count + bins * SMOOTHING
    result = 0.0
    for index, count in enumerate(expected.count):
        baseline = (count + SMOOTHING) / reference_total
        actual = (observed[index] + SMOOTHING) / observed_total
        result += (actual - baseline) * log(actual / baseline)
    return result


class Drift:
    def __init__(self, profiles: Reference | None) -> None:
        self.reference = profiles
        self.recent: dict[tuple[Regime, str], deque[int]] = {}
        self.counts: dict[tuple[Regime, str], Counter[int]] = {}

    def clone(self) -> "Drift":
        result = Drift(self.reference)
        result.recent = {key: window.copy() for key, window in self.recent.items()}
        result.counts = {key: counts.copy() for key, counts in self.counts.items()}
        return result

    def update(self, row: Scored) -> None:
        if self.reference is None:
            return
        regime = row.feature.regime
        profile = self.reference.regimes.get(regime, {})
        if not profile:
            return
        for name, value in _values(row).items():
            index = profile[name].index(value)
            key = (regime, name)
            recent = self.recent.setdefault(key, deque())
            counts = self.counts.setdefault(key, Counter())
            if len(recent) == WINDOW:
                counts[recent.popleft()] -= 1
            counts[index] += 1
            recent.append(index)

    def summary(self) -> dict[str, object]:
        if self.reference is None:
            return {"available": False, "reason": "no_training_reference"}
        by_regime = {}
        for regime, profile in self.reference.regimes.items():
            results = {}
            for name, bins in profile.items():
                key = (regime, name)
                n = len(self.recent.get(key, ()))
                results[name] = {
                    "observations": n,
                    "psi": psi(bins, self.counts.get(key, Counter()), n),
                    "reference_constant": bins.constant is not None,
                }
            by_regime[regime.value] = {
                "inputs": {name: results[name] for name in FEATURES},
                "score": results["score"],
            }
        return {
            "available": True,
            "training_reference": self.reference.binding,
            "advisory_only": True,
            "by_regime": by_regime,
        }

"""Streaming correctness, reliability and artifact boundaries."""

import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from machinarch.config import ResourceLimits
from machinarch.learning.detectors import CLASSICAL, DetectorId, Model, fit
from machinarch.learning.features import STABLE
from machinarch.learning.metrics import Incident, Timeline, incidents
from machinarch.learning.pipeline import Data, PartitionStream, prepare_training
from machinarch.learning.protocol import PROTOCOL_SHA256, AlarmPolicy, frozen_protocol
from machinarch.neural.model import Autoencoder, NeuralModel, Normalization, execution
from machinarch.neural.protocol import experiment
from machinarch.streaming.alarms import IncidentMachine
from machinarch.streaming.controller import Journal, OpenSession, Service, ServiceError
from machinarch.streaming.drift import MINIMUM, Drift, _bins, psi, reference
from machinarch.streaming.engine import Cursor, delay, fault_observations, score_rows
from machinarch.streaming.evidence import export, verify
from machinarch.streaming.parity import CLASSICAL_ATOL, CLASSICAL_RTOL, NEURAL_ATOL, NEURAL_RTOL
from machinarch.streaming.registry import Loaded, Registry
from machinarch.telemetry.acquire import DatasetError, FileDigest
from machinarch.telemetry.metropt import Quality
from machinarch.telemetry.synthetic import Fault, Scenario

GOOD_DIGEST = FileDigest(bytes=1, sha256="0" * 64)


def policy(**changes: int | float) -> AlarmPolicy:
    return frozen_protocol().alarm.model_copy(update=changes)


def case(folder: Path, model: Model | NeuralModel) -> Loaded:
    base = frozen_protocol()
    data = Data(
        "synthetic", base, ResourceLimits(max_batch_rows=128, max_memory_mib=64, max_workers=1)
    )
    return Loaded(
        "a" * 32,
        folder,
        data,
        model,
        0.0,
        10,
        policy(),
        PROTOCOL_SHA256,
        {"metadata": GOOD_DIGEST},
        GOOD_DIGEST,
        "0" * 64,
        "1" * 40,
        None,
        0.0,
    )


@pytest.fixture(scope="module")
def model_states(tmp_path_factory: pytest.TempPathFactory) -> dict[DetectorId, Loaded]:
    root = tmp_path_factory.mktemp("streaming")
    base = frozen_protocol()
    data = Data(
        "synthetic", base, ResourceLimits(max_batch_rows=128, max_memory_mib=64, max_workers=1)
    )
    _, _, bank = prepare_training(data)
    models = {kind: case(root, fit(kind, bank, base)) for kind in CLASSICAL}
    frozen = experiment(base)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1749)
        net = Autoencoder(frozen.architecture, frozen.infer_batch)
    models[DetectorId.TCN] = case(
        root,
        NeuralModel(
            net,
            Normalization(center=(0.0,) * 7, scale=(1.0,) * 7),
            {regime: 100 for regime in STABLE},
            frozen,
            "cpu",
        ),
    )
    return models


@pytest.fixture
def loaded(model_states: dict[DetectorId, Loaded]) -> Loaded:
    return model_states[DetectorId.PCA]


@given(
    st.lists(
        st.tuples(
            st.sampled_from([5, 10, 15, 40]),
            st.sampled_from(
                [None, 0.0, 0.84, 0.85, 1.0, 1.01, 2.0],
            ),
        ),
        max_size=140,
    ),
    st.integers(min_value=1, max_value=5),
    st.integers(min_value=0, max_value=35),
    st.integers(min_value=0, max_value=60),
    st.integers(min_value=0, max_value=70),
)
def test_incremental_incidents_match_frozen_offline(
    values: list[tuple[int, float | None]],
    persistence: int,
    minimum: int,
    merge: int,
    cooldown: int,
) -> None:
    alarm = policy(
        persistence=persistence,
        minimum_seconds=minimum,
        merge_seconds=merge,
        cooldown_seconds=cooldown,
    )
    machine = IncidentMachine(1.0, alarm, 15)
    clocks = np.cumsum(np.asarray([delta for delta, _ in values], dtype=np.int64))
    scores = np.array([value if value is not None else np.nan for _, value in values])
    events = [
        event
        for i, (clock, (_, score)) in enumerate(zip(clocks, values, strict=True))
        for event in machine.update(int(clock), i + 1, score)
    ]
    events.extend(machine.finish())
    final = [
        Incident(event.start, event.end, event.segment)
        for event in events
        if event.state == "finalized"
    ]
    assert final == incidents(Timeline(clocks, scores, 10, 15), 1.0, alarm)
    for event in events:
        assert event.start <= event.end


def test_alarm_lifecycle_threshold_equality_and_merge() -> None:
    machine = IncidentMachine(1.0, policy(persistence=2, minimum_seconds=10), 15)
    assert not machine.update(0, 1, 1.0)
    assert not machine.update(10, 2, 1.1)
    assert machine.state == "candidate"
    (event,) = machine.update(20, 3, 1.1)
    assert event.state == "confirmed" and event.start == 20
    (closing,) = machine.update(30, 4, 0.0)
    assert closing.state == "closing"
    assert not machine.update(40, 5, 1.1)
    (merged,) = machine.update(50, 6, 1.1)
    assert merged.id == event.id and merged.start == 20 and merged.end == 50
    (final,) = machine.update(60, 7, None)
    assert final.state == "finalized"
    assert str(machine.state) == "unscorable"


@pytest.mark.parametrize("kind", [*CLASSICAL, DetectorId.TCN])
def test_streaming_batch_features_scores_and_attribution(
    kind: DetectorId,
    model_states: dict[DetectorId, Loaded],
) -> None:
    from itertools import islice

    sample = model_states[kind]
    temporal = kind is DetectorId.TCN
    with execution("cpu", 1):
        stream = score_rows(sample, "test")
        narrow = score_rows(sample, "test", batch_rows=1)
        reference_stream = PartitionStream(sample.data, "test", 10, temporal=temporal)
        try:
            for first, second, feature in islice(
                zip(stream, narrow, reference_stream, strict=True), 400
            ):
                assert first.reason == second.reason
                for key in ("clock", "source_row", "flatline_mask", "regime", "reason"):
                    assert getattr(first.feature, key) == getattr(feature, key)
                for key in ("values", "window", "ewma_residual"):
                    expected = getattr(feature, key)
                    actual = getattr(second.feature, key)
                    if expected is None:
                        assert actual is None
                    else:
                        np.testing.assert_array_equal(actual, expected)
                if first.score is None:
                    assert second.score is None
                    continue
                atol, rtol = (
                    (NEURAL_ATOL, NEURAL_RTOL) if temporal else (CLASSICAL_ATOL, CLASSICAL_RTOL)
                )
                assert second.score is not None
                np.testing.assert_allclose(first.score, second.score, atol=atol, rtol=rtol)
                if first.attribution is not None:
                    np.testing.assert_allclose(
                        np.asarray(first.attribution),
                        np.asarray(second.attribution),
                        atol=atol,
                        rtol=rtol,
                    )
                else:
                    assert second.attribution is None
                assert (first.score > 0) == (second.score is not None and second.score > 0)
        finally:
            stream.close()
            narrow.close()


@pytest.mark.parametrize(
    ("kind", "channel", "length"),
    [
        (Fault.MISSING, "tp3", 2),
        (Fault.DROPOUT, None, 3),
        (Fault.SPIKE, "tp3", 1),
        (Fault.DRIFT, "tp3", 12),
        (Fault.STUCK, "tp3", 64),
        (Fault.DUPLICATE, None, 2),
        (Fault.REORDER, None, 3),
        (Fault.INVALID_DIGITAL, "comp", 2),
    ],
)
def test_fault_injection(
    loaded: Loaded,
    kind: Fault,
    channel: str | None,
    length: int,
) -> None:
    scenario = Scenario(
        fault=kind, seed=12, steps=128, start=40, length=length, channel=channel, amplitude=2.0
    )
    observations = list(fault_observations(scenario))
    assert observations == list(fault_observations(scenario))
    cursor = Cursor(loaded, scenario=scenario)
    frames = []
    try:
        while (frame := cursor.advance()) is not None:
            frames.append(frame)
    finally:
        cursor.close()
    reasons = [frame.scored.reason for frame in frames]
    if kind is Fault.DROPOUT:
        assert len(frames) == 125 and any(frame.gap for frame in frames)
        assert "gap_reset" in reasons
    elif kind is Fault.MISSING:
        assert reasons.count("missing_measurement") == 2
    elif kind is Fault.INVALID_DIGITAL:
        assert reasons.count("invalid_measurement") == 2
        assert observations[40].quality_codes is not None
        assert observations[40].quality_codes[7] == Quality.INVALID_DIGITAL
    elif kind is Fault.DUPLICATE:
        assert reasons.count("duplicate_clock") == 2
    elif kind is Fault.REORDER:
        assert reasons.count("clock_regression") == 2
    elif kind is Fault.STUCK:
        assert any(frame.scored.feature.flatline_mask & 2 for frame in frames)
    else:
        assert observations[40].analog[1] is not None
        assert float(observations[40].analog[1]) > 2.12


def test_inference_failure_is_not_a_score(loaded: Loaded, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError("framework failure")

    monkeypatch.setattr(loaded.model, "batch", broken)
    with pytest.raises(DatasetError, match="batch"):
        next(score_rows(loaded, "test", batch_rows=129))
    cursor = Cursor(loaded)
    try:
        for _ in range(120):
            frame = cursor.advance()
            assert frame is not None
            assert frame.scored.score is None
        assert cursor.failures > 0
    finally:
        cursor.close()


def test_delay_and_delivery_clock() -> None:
    assert delay(10, "1x", False, "preserve") == 10
    assert delay(10, "10x", False, "preserve") == 1
    assert delay(10, "100x", False, "preserve") == 0.1
    assert delay(50, "100x", True, "compress") == 0.01
    assert delay(50, "100x", True, "preserve") == 0.5
    assert delay(50, "unpaced", True, "preserve") == 0


def test_journal_reconnect_order_and_slow_client() -> None:
    async def run() -> None:
        journal = Journal("session", capacity=4)
        journal.publish("session_status", {})
        journal.publish("telemetry", {})
        stream = journal.subscribe(0)
        try:
            first = await anext(stream)
            assert first.startswith(b"id: 1\n")
            resumed = journal.subscribe(1)
            try:
                assert (await anext(resumed)).startswith(b"id: 2\n")
            finally:
                await resumed.aclose()
            for _ in range(8):
                journal.publish("telemetry", {})
            error = await anext(stream)
            assert b"resync_required" in error
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
            with pytest.raises(ServiceError, match="resync_required"):
                journal.validate(1)
            assert journal.pressure == 1
            assert journal.peak == 4 and journal.clients == 0
            assert journal.disconnects == 2
        finally:
            await stream.aclose()

    asyncio.run(run())


def test_reference_is_regime_conditioned_and_immutable(loaded: Loaded, tmp_path: Path) -> None:
    profile = reference(loaded, tmp_path)
    assert reference(loaded, tmp_path) == profile
    assert set(profile.regimes) == set(STABLE)
    reference_bins = _bins([1.0] * MINIMUM)
    assert reference_bins.constant == 1.0 and reference_bins.index(1.0) == 1
    assert psi(reference_bins, Counter({1: MINIMUM - 1}), MINIMUM - 1) is None
    assert psi(reference_bins, Counter({1: MINIMUM}), MINIMUM) == 0
    changed = psi(reference_bins, Counter({2: MINIMUM}), MINIMUM)
    assert changed is not None and changed > 1
    monitor = Drift(profile)
    score_stream = score_rows(loaded, "test")
    try:
        for _, row in zip(range(1600), score_stream, strict=False):
            monitor.update(row)
    finally:
        score_stream.close()
    assert all(len(values) <= 512 for values in monitor.recent.values())
    path = tmp_path / "references" / profile.binding / "reference.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(DatasetError, match="integrity"):
        reference(loaded, tmp_path)


def test_seek_step_restart_isolation_and_evidence(loaded: Loaded, tmp_path: Path) -> None:
    from threading import Event

    from machinarch.streaming.controller import Session

    async def run() -> None:
        with ThreadPoolExecutor(max_workers=1) as worker:
            session = Session(
                loaded, OpenSession("synthetic", speed="unpaced"), None, worker, Event()
            )
            other = Session(loaded, OpenSession("synthetic"), None, worker, Event())
            try:
                await session.seek(180)
                await session.control("step")
                first = session.last_frame
                assert first is not None and first["position"] == 181
                assert other.playback.cursor.position == 0
                session.rate = -float("inf")
                clock = first["clock_s"]
                assert isinstance(clock, int)
                await session.control("seek", clock=clock)
                await session.control("step")
                assert (
                    session.last_frame is not None and session.last_frame["score"] == first["score"]
                )
                assert session.sequence == 2
                assert session.playback.cursor.position == 181
                assert session.generation == 3
                alarm = next(iter(session.playback.incidents.values()))
                result = export(tmp_path, session, alarm, session.generation, 181)
                assert verify(tmp_path / "exports" / result.id) == result
                path = tmp_path / "exports" / result.id / "manifest.json"
                path.write_text('{"files":{"../escape":{}}}', encoding="utf-8")
                with pytest.raises(ValueError):
                    verify(path.parent)
                session.rate = -float("inf")
                await session.control("restart")
                assert session.playback.cursor.position == 0
                assert not session.playback.incidents
                await session.control("start")
                await asyncio.sleep(0.04)
                await session.control("pause")
                position = session.playback.cursor.position
                assert position > 0
                await asyncio.sleep(0.02)
                assert session.playback.cursor.position == position
                await session.control("stop")
                assert session.status == "stopped"
            finally:
                await session.close()
                await other.close()

    asyncio.run(run())


def test_session_capacity_and_cleanup(
    loaded: Loaded, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Registry, "load", lambda *_: loaded)
    monkeypatch.setattr("machinarch.streaming.controller.reference", lambda *_: None)

    async def run() -> None:
        service = Service(Registry(tmp_path, tmp_path, tmp_path))
        try:
            session = await service.create(OpenSession("synthetic"))
            with pytest.raises(ServiceError, match="session_capacity"):
                await service.create(OpenSession("synthetic"))
            await service.delete(session.id)
            replacement = await service.create(OpenSession("synthetic"))
            assert replacement.id != session.id
        finally:
            await service.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("method", "path", "headers", "body", "code"),
    [
        ("GET", "/healthz", {"Host": "evil.example:8765"}, b"", 421),
        ("GET", "/healthz", {"Origin": "https://evil.example"}, b"", 403),
        ("GET", "/readyz", {}, b"", 401),
        ("GET", "/api/v1/datasets?token=example", {}, b"", 401),
        ("GET", "/readyz", {"Authorization": "Bearer wrong"}, b"", 401),
        ("GET", "/docs", {"Authorization": "Bearer test-token"}, b"", 404),
        ("POST", "/api/v1/replay/sessions", {"Authorization": "Bearer test-token"}, b"{}", 403),
        (
            "POST",
            "/api/v1/replay/sessions",
            {
                "Authorization": "Bearer test-token",
                "X-Machinarch-Intent": "control",
                "Origin": "http://localhost:8765",
            },
            b"{}",
            403,
        ),
        (
            "POST",
            "/api/v1/replay/sessions",
            {
                "Authorization": "Bearer test-token",
                "X-Machinarch-Intent": "control",
            },
            b"x" * 8193,
            413,
        ),
        ("GET", "/api/v1/replay/sessions/abc", {"Authorization": "Bearer test-token"}, b"", 422),
    ],
)
def test_api_security(
    tmp_path: Path,
    method: str,
    path: str,
    headers: dict[str, str],
    body: bytes,
    code: int,
) -> None:
    import httpx

    from machinarch.streaming.api import create_app

    limits = ResourceLimits(max_batch_rows=128, max_memory_mib=64, max_workers=1)
    app = create_app(Registry(tmp_path, tmp_path, tmp_path), limits, "test-token")

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8765"
        ) as client:
            reply = await client.request(method, path, headers=headers, content=body)
            assert reply.status_code == code
            assert set(reply.json()) == {"error"}

    try:
        asyncio.run(run())
    finally:
        app.state.replay.worker.shutdown()


def test_api_reports_schema_and_rejects_bad_controls(tmp_path: Path) -> None:
    import httpx

    from machinarch.streaming.api import authority, create_app

    for host in ("0.0.0.0", "::", "localhost", "192.0.2.1"):
        with pytest.raises(ValueError):
            authority(host, 8765)
    app = create_app(
        Registry(tmp_path, tmp_path, tmp_path),
        ResourceLimits(max_batch_rows=128, max_memory_mib=64, max_workers=1),
        "test-token",
    )
    headers = {"Authorization": "Bearer test-token", "X-Machinarch-Intent": "control"}

    async def run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://127.0.0.1:8765",
            headers=headers,
        ) as client:
            schema = (await client.get("/api/v1/openapi.json")).json()
            assert "TelemetryFrame" in schema["components"]["schemas"]
            assert "EventEnvelope" in schema["components"]["schemas"]
            assert schema["security"] == [{"LocalBearer": []}]
            prefix = "/api/v1/replay/sessions"
            malformed = (
                (prefix, {"dataset": "synthetic", "run": "../private"}),
                (f"{prefix}/{'1' * 32}/control", {"action": "step", "position": 1}),
                (f"{prefix}/{'1' * 32}/control", {"action": "seek", "position": "1"}),
            )
            for path, data in malformed:
                assert (await client.post(path, json=data)).status_code == 422

    try:
        asyncio.run(run())
    finally:
        app.state.replay.worker.shutdown()


def test_real_loopback_http_and_sse(
    tmp_path: Path,
    loaded: Loaded,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import socket
    from dataclasses import replace
    from threading import Thread
    from time import monotonic, sleep

    import httpx
    import uvicorn

    from machinarch.streaming.api import create_app

    limits = loaded.data.limits.model_copy(update={"max_batch_rows": 1})
    loaded = replace(loaded, data=replace(loaded.data, limits=limits))
    monkeypatch.setattr(Registry, "load", lambda *_: loaded)
    monkeypatch.setattr("machinarch.streaming.controller.reference", lambda *_: None)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        port = int(listener.getsockname()[1])
        origin = f"http://127.0.0.1:{port}"
        app = create_app(
            Registry(tmp_path, tmp_path, tmp_path), loaded.data.limits, "test-token", port=port
        )
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            proxy_headers=False,
            access_log=False,
            log_level="error",
            timeout_graceful_shutdown=3,
        )
        server = uvicorn.Server(config)
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        start = monotonic()
        try:
            while not server.started:
                assert worker.is_alive() and monotonic() - start < 8
                sleep(0.01)
            with httpx.Client(base_url=origin, timeout=5, trust_env=False) as client:
                assert client.get("/healthz").status_code == 200
                client.headers.update(
                    {
                        "Authorization": "Bearer test-token",
                        "X-Machinarch-Intent": "control",
                        "Origin": origin,
                    }
                )
                result = client.post("/api/v1/replay/sessions", json={"dataset": "synthetic"})
                assert result.status_code == 201
                prefix = "/api/v1/replay/sessions/" + result.json()["id"]
                assert client.post(prefix + "/control", json={"action": "step"}).status_code == 200
                with client.stream(
                    "GET", prefix + "/events", headers={"Last-Event-ID": "1"}
                ) as sse:
                    assert sse.status_code == 200
                    first_event = next(sse.iter_lines())
                    assert first_event == "id: 2"
                view = client.get(prefix).json()
                assert view["position"] == 1
                assert view["frame"]["score"] is None
                assert view["frame"]["score_unavailable_reason"] == "embargo"
                # Resume SSE after a seek that can reuse a block from normal playback.
                after = view["event_cursor"]
                seek = client.post(prefix + "/control", json={"action": "seek", "position": 130})
                assert seek.json()["generation"] == 2
                assert client.post(prefix + "/control", json={"action": "step"}).is_success
                with client.stream(
                    "GET", prefix + "/events", headers={"Last-Event-ID": str(after)}
                ) as sse:
                    lines = sse.iter_lines()
                    for delta, kind in enumerate(
                        ("session_status", "session_status", "telemetry"), 1
                    ):
                        assert next(lines) == f"id: {after + delta}"
                        assert next(lines) == f"event: {kind}"
                        payload = json.loads(next(lines).removeprefix("data: "))["data"]
                        assert next(lines) == ""
                    assert payload["generation"] == 2 and payload["position"] == 131
                    assert payload["sequence"] == 2
                assert client.delete(prefix).status_code == 200
                assert client.get(prefix).status_code == 404
        finally:
            server.should_exit = True
            worker.join(8)
        assert not worker.is_alive()


def test_playback_speeds_only_change_delivery_timing(
    loaded: Loaded,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from threading import Event

    from machinarch.learning.features import Observation
    from machinarch.streaming.controller import Session
    from machinarch.streaming.engine import PLAYBACK_RATES

    begin, _ = loaded.data.protocol.synthetic.bounds("test")
    first = begin + loaded.data.protocol.embargo_seconds

    def tiny(_data: Data, _phase: str) -> list[Observation]:
        return [Observation(i + 1, first + i, (1.2,) * 7, 1.0, 0.0) for i in range(2)]

    monkeypatch.setattr(Data, "partition", tiny)

    async def run() -> None:
        digests = []
        with ThreadPoolExecutor(max_workers=1) as worker:
            for speed in PLAYBACK_RATES:
                spec = OpenSession("synthetic", speed=speed)
                session = Session(loaded, spec, None, worker, Event())
                try:
                    await session.control("start")
                    assert session.task is not None
                    await asyncio.wait_for(session.task, 3)
                    assert session.status == "completed"
                    assert session.playback.cursor.position == 2
                    digests.append(session.frame_digest.hexdigest())
                finally:
                    await session.close()
        assert len(set(digests)) == 1

    asyncio.run(run())


def test_seek_failure_preserves_state_and_cancelled_replay_closes(
    loaded: Loaded,
) -> None:
    from threading import Event

    from machinarch.streaming.controller import Session

    async def run() -> None:
        with ThreadPoolExecutor(max_workers=1) as worker:
            session = Session(loaded, OpenSession("synthetic"), None, worker, Event())
            try:
                await session.control("step")
                before = session.playback.cursor
                session.cancelled.set()
                with pytest.raises(ServiceError, match="seek_cancelled"):
                    await session.seek(100)
                assert session.playback.cursor is before
                assert session.status == "paused"
                assert before.position == 1
                assert session.problem == "seek_cancelled_or_expired"
            finally:
                await session.close()
            assert session.journal.closed
            assert session.cancelled.is_set()

    asyncio.run(run())


def test_slow_clients_and_oversized_events_are_bounded() -> None:
    async def run() -> None:
        journal = Journal("session")
        journal.publish("session_status", {})
        clients = [journal.subscribe(0) for _ in range(4)]
        try:
            for client in clients:
                await anext(client)
            with pytest.raises(ServiceError, match="client_capacity"):
                journal.validate(0)
            rejected = journal.subscribe(0)
            try:
                assert b"client_capacity_exceeded" in await anext(rejected)
            finally:
                await rejected.aclose()
            with pytest.raises(ServiceError, match="event_capacity"):
                journal.publish("telemetry", {"body": "x" * 17000})
            assert journal.head == 1 and len(journal.events) == 1
        finally:
            for client in clients:
                await client.aclose()
        assert journal.clients == 0

    asyncio.run(run())


def test_export_storage_quota_is_explicit(loaded: Loaded, tmp_path: Path) -> None:
    from threading import Event

    from machinarch.streaming.alarms import Alarm
    from machinarch.streaming.controller import Session
    from machinarch.streaming.evidence import MAX_EXPORTS

    root = tmp_path / "exports"
    root.mkdir()
    for index in range(MAX_EXPORTS):
        (root / str(index)).mkdir()
    with ThreadPoolExecutor(max_workers=1) as worker:
        session = Session(loaded, OpenSession("synthetic"), None, worker, Event())
        try:
            with pytest.raises(ServiceError, match="export_storage_exhausted"):
                export(tmp_path, session, Alarm(1, "confirmed", 0, 10, 1, 1, 2), 1, 2)
        finally:
            asyncio.run(session.close())


def test_cli_shutdown_removes_credential(tmp_path: Path) -> None:
    import os
    import socket
    import subprocess
    import sys
    from time import monotonic, sleep

    import httpx

    if os.name == "nt":
        pytest.skip("subprocess SIGTERM exercises graceful shutdown on POSIX")
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = int(available.getsockname()[1])
    work = tmp_path / "server-state"
    log = tmp_path / "server.log"
    with log.open("w", encoding="utf-8") as writer:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "machinarch",
                "serve",
                "--port",
                str(port),
                "--work-dir",
                str(work),
            ],
            stdout=writer,
            stderr=subprocess.STDOUT,
        )
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=1, trust_env=False) as c:
                deadline = monotonic() + 15
                while monotonic() < deadline and process.poll() is None:
                    try:
                        if c.get("/healthz").status_code == 200:
                            break
                    except httpx.RequestError:
                        pass
                    sleep(0.05)
                else:
                    pytest.fail("CLI loopback service failed to start")
            (file,) = (work / "credentials").glob("session-*/credential")
            assert file.stat().st_mode & 0o777 == 0o600
            token = file.read_text(encoding="ascii").strip()
            assert len(token) >= 32
        finally:
            process.terminate()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
    assert not file.exists()
    assert token not in log.read_text(encoding="utf-8")


@pytest.mark.parametrize("kind", [DetectorId.PCA, DetectorId.TCN])
def test_seek_matches_partition_replay(
    model_states: dict[DetectorId, Loaded], kind: DetectorId, tmp_path: Path
) -> None:
    from threading import Event

    from machinarch.streaming.controller import Session

    loaded = model_states[kind]

    async def run() -> None:
        with ThreadPoolExecutor(1) as worker:
            s = Session(
                loaded, OpenSession("synthetic"), reference(loaded, tmp_path), worker, Event()
            )
            try:
                assert not s.checkpoints.blocks and not s.checkpoints.buffered
                await s.advance(128)
                assert list(s.checkpoints.blocks) == [128]
                for target in (128, 190, 190, 127, 129, 256, 255, 1300, 1280):
                    before = s.journal.head
                    s.rate = -float("inf")
                    await s.seek(target)
                    assert s.journal.head == before + 2
                    assert all(
                        b"event: session_status" in event.message
                        for event in s.journal.events
                        if event.id > before
                    )
                    actual = s.playback
                    expected = s.fresh()
                    for _ in range(target):
                        assert expected.advance() is not None
                    # Cross a block and a valve transition after restoring the next observation.
                    for _ in range(160):
                        assert vars(actual.cursor.alarm) == vars(expected.cursor.alarm)
                        assert actual.incidents == expected.incidents
                        assert actual.finalized_count == expected.finalized_count
                        left, right = actual.advance(), expected.advance()
                        assert left is not None and right is not None
                        assert s.payload(left) == s.payload(right)
                        assert left.incidents == right.incidents
                    assert actual.drift.recent == expected.drift.recent
                    assert actual.drift.counts == expected.drift.counts
                    assert actual.cursor.scored == expected.cursor.scored
                    assert actual.cursor.unscorable == expected.cursor.unscorable
                    expected.cursor.close()
            finally:
                await s.close()

    with execution("cpu", 1):
        asyncio.run(run())


@pytest.mark.parametrize("fault", [Fault.REORDER, Fault.DUPLICATE, Fault.DROPOUT, Fault.STUCK])
def test_seek_clock_uses_first_acquisition_match(loaded: Loaded, fault: Fault) -> None:
    from threading import Event

    from machinarch.streaming.controller import Session

    scenario = Scenario(
        fault=fault,
        seed=12,
        steps=320,
        start=126,
        length=8,
        channel="tp3" if fault == Fault.STUCK else None,
        amplitude=2.0,
    )
    items = list(fault_observations(scenario))
    clock = items[125].clock + 40
    target = next(i for i, row in enumerate(items) if row.clock >= clock)

    async def run() -> None:
        with ThreadPoolExecutor(1) as worker:
            s = Session(loaded, OpenSession("synthetic", scenario=scenario), None, worker, Event())
            try:
                await s.seek(133)
                s.rate = -float("inf")
                await s.seek(0, clock=clock)
                assert s.playback.cursor.position == target
                reference = s.fresh()
                for _ in range(target):
                    reference.advance()
                for row in items[target:270]:
                    a, b = s.playback.advance(), reference.advance()
                    assert a and b and a.scored.observation == row
                    assert s.payload(a) == s.payload(b) and a.incidents == b.incidents
                reference.cursor.close()
            finally:
                await s.close()

    asyncio.run(run())


def test_checkpoint_eviction_and_rollback(loaded: Loaded, monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event

    from machinarch.streaming.controller import Session

    monkeypatch.setattr("machinarch.streaming.controller.BLOCK_CHECKPOINTS", 2)

    async def run() -> None:
        with ThreadPoolExecutor(1) as worker:
            s = Session(loaded, OpenSession("synthetic"), None, worker, Event())
            try:
                for pos in (385, 386, 387):
                    s.rate = -float("inf")
                    await s.seek(pos)
                cache = s.checkpoints
                assert list(cache.blocks) == [256, 384]
                assert list(cache.buffered) == [386, 387]
                assert cache.nearest(255, None) is None
                assert cache.nearest(385, None) is cache.blocks[384]
                assert cache.nearest(386, None) is cache.buffered[386]
                before = s.playback
                s.rate = -float("inf")
                with pytest.raises(ServiceError, match="out_of_bounds"):
                    await s.seek(4801)
                assert s.playback is before and s.checkpoints is cache
                assert list(cache.blocks) == [256, 384]

                entered, release = Event(), Event()
                original = Data.partition

                def blocked(data: Data, phase: str) -> None:
                    entered.set()
                    assert release.wait(5)
                    raise DatasetError("reader failed")

                monkeypatch.setattr(Data, "partition", blocked)
                s.rate = -float("inf")
                task = asyncio.create_task(s.seek(700))
                assert await asyncio.to_thread(entered.wait, 5)
                task.cancel()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert s.problem == "seek_cancelled"
                s.rate = -float("inf")
                with pytest.raises(ServiceError, match="seek_failed"):
                    await s.seek(700)
                assert s.playback is before and s.checkpoints is cache
                assert s.generation == 4 and s.status == "paused"
                monkeypatch.setattr(Data, "partition", original)
                await s.control("step")
                assert s.last_frame and s.last_frame["position"] == 388
                s.rate = -float("inf")
                await s.seek(127)
                assert s.playback.cursor.position == 127
            finally:
                await s.close()

    asyncio.run(run())


def test_restore_closing_merge_and_cooldown(
    loaded: Loaded, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace
    from threading import Event

    from machinarch.learning.detectors import Numeric
    from machinarch.learning.features import Feature
    from machinarch.streaming.controller import Session

    # Two highs confirm. A new confirmation after 30s merges, after 50s is suppressed.
    fixture = replace(loaded, threshold=0.5, policy=policy(persistence=2, minimum_seconds=10))
    calls = 0
    highs = {123, 124, 125, 126, 128, 129, 133, 134, 137, 138}

    def scripted(batch: tuple[Feature, ...], *args: object) -> dict[DetectorId, Numeric]:
        nonlocal calls
        calls += 1
        return {
            fixture.model.kind: np.array(
                [
                    float(row.source_row % 4800 in highs) if row.reason is None else np.nan
                    for row in batch
                ]
            )
        }

    monkeypatch.setattr("machinarch.streaming.engine._score_batch", scripted)

    async def run() -> None:
        with ThreadPoolExecutor(1) as worker:
            s = Session(fixture, OpenSession("synthetic"), None, worker, Event())
            try:
                for pos in (127, 127, 133, 133):
                    s.rate = -float("inf")
                    await s.seek(pos)
                    alarm = s.playback.cursor.alarm
                    if pos == 127:
                        assert alarm.pending and alarm.pending.state == "closing"
                    else:
                        assert alarm.previous_end and alarm.high == 1
                        assert s.playback.finalized_count == 1
                    if pos == 127 and s.generation == 2:
                        continue
                    for _ in range(138 - pos):
                        await s.control("step")
                    assert alarm.count == 2
                    assert s.playback.finalized_count == 1
                    assert s.playback.incidents[1].last_row % 4800 == 129
                    assert s.playback.incidents[2].first_row % 4800 == 138
                assert calls == 3
            finally:
                await s.close()

    asyncio.run(run())

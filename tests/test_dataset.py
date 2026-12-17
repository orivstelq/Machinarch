import csv
import io
import json
import stat
import zipfile
from datetime import UTC
from pathlib import Path
from urllib.request import Request

import duckdb
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from typer.testing import CliRunner

from machinarch.cli import app
from machinarch.config import ResourceLimits
from machinarch.telemetry import Validity
from machinarch.telemetry.acquire import (
    ARCHIVE_LIMIT,
    CSV_MEMBER,
    DOWNLOAD,
    DatasetError,
    FileDigest,
    OfficialRedirects,
    extract,
    fetch,
    hash_file,
    registry,
    stream_digest,
    verify_raw,
)
from machinarch.telemetry.ingest import ImportOptions, ingest
from machinarch.telemetry.metropt import (
    HEADER,
    Quality,
    Regime,
    clock_seconds,
    get_zone,
    source_rows,
    to_sample,
    valve_state,
)
from machinarch.telemetry.quality import OUTPUT_COLUMNS, PhysicalRange
from machinarch.telemetry.storage import engine, iter_replay, open_normalized, query, verify_replay

LIMITS = ResourceLimits(max_batch_rows=2, max_memory_mib=128, max_workers=1)


def csv_fixture() -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)

    def row(index: int, clock: str, **changes: str) -> None:
        signals = ["1.0"] * 7 + ["0", "1"] + ["0"] * 6
        for channel, value in changes.items():
            signals[HEADER.index(channel) - 2] = value
        writer.writerow([index, f"2020-02-01 {clock}", *signals])

    row(10, "00:00:00")
    row(20, "00:00:20", TP3="nan", COMP="2")
    row(30, "00:00:10", TP2="", DV_pressure="inf", Oil_temperature="bad", H1="400")
    row(40, "00:00:20", TP3="17", COMP="1", DV_eletric="0")
    row(50, "00:00:30", COMP="1", DV_eletric="0")
    row(60, "00:00:40", COMP="0", DV_eletric="1")
    row(70, "00:01:20", COMP="1", DV_eletric="1")
    return out.getvalue()


@pytest.fixture
def loaded_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path.resolve() / "registry"

    def fixture_download(target: Path) -> tuple[str, FileDigest]:
        with zipfile.ZipFile(target, "w") as archive:
            archive.writestr(CSV_MEMBER, csv_fixture())
        return DOWNLOAD, hash_file(target, ARCHIVE_LIMIT)

    monkeypatch.setattr("machinarch.telemetry.acquire.download", fixture_download)
    fetch(root)
    return root


def test_full_offline_lifecycle(
    loaded_registry: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_network(*args: object, **kwargs: object) -> None:
        pytest.fail("offline operation attempted network access")

    monkeypatch.setattr("socket.create_connection", no_network)
    monkeypatch.setattr("machinarch.telemetry.acquire.download", no_network)
    provenance = verify_raw(loaded_registry)
    assert fetch(loaded_registry) == provenance
    report = ingest(
        loaded_registry,
        LIMITS,
        ImportOptions(
            timezone="UTC",
            flatline_after=2,
            ranges={"h1": PhysicalRange(minimum=-1.0, maximum=50.0, rationale="fixture only")},
        ),
    )
    assert report.normalized_rows == report.source_rows == 7
    assert report.effective_batch_rows == 2
    assert report.rows_with_missing_measurements == 1
    assert report.rows_with_invalid_measurements == 2
    assert report.quality_counts["tp2"]["missing"] == 1
    assert report.quality_counts["tp3"]["non_finite"] == 1
    assert report.quality_counts["dv_pressure"]["non_finite"] == 1
    assert report.quality_counts["oil_temperature"]["non_numeric"] == 1
    assert report.quality_counts["comp"]["invalid_digital"] == 1
    assert report.quality_counts["h1"]["out_of_range"] == 1
    assert report.timestamps["source_clock_reversals"] == 1
    assert report.timestamps["duplicate_timestamps"] == 1
    assert report.timestamps["conflicting_duplicate_observations"] == 1
    assert report.timestamps["gap_count"] == 1
    assert report.timestamps["estimated_missing_observations_in_gaps"] == 3
    assert report.timestamps["largest_observed_gap_seconds"] == 40
    assert report.timestamps["dominant_positive_interval_seconds"] == 10
    assert report.regimes["loaded"] == 2
    assert report.regimes["off_or_offloaded"] == 1
    assert report.regimes["transition"] == 1
    assert report.suspected_flatline_counts["motor_current"] > 0
    assert "comp" not in report.suspected_flatline_counts

    folder, manifest = open_normalized(loaded_registry)
    batches = list(iter_replay(folder, manifest.parts, LIMITS))
    assert all(1 <= len(batch) <= 2 for batch in batches)
    rows = [dict(zip(OUTPUT_COLUMNS, row, strict=True)) for batch in batches for row in batch]
    assert [row["source_row"] for row in rows] == [1, 3, 2, 4, 5, 6, 7]
    assert rows[1]["source_index"] == 30
    assert rows[1]["clock_regression"] is True
    assert rows[3]["conflicting_duplicate"] is True
    meta = json.loads((folder / "annotations.json").read_text())
    assert meta["unlabeled"] == "unknown"
    assert [note["source_report_id"] for note in meta["notes"]] == ["#1", "#1", "#3", "#4"]
    assert verify_replay(folder, manifest, LIMITS) == (7, report.logical_replay_sha256)
    single = ResourceLimits(max_batch_rows=1, max_memory_mib=128, max_workers=1)
    assert verify_replay(folder, manifest, single) == (7, report.logical_replay_sha256)
    sensor = to_sample(rows[1], "tp2", manifest.timezone)
    assert sensor.validity is Validity.MISSING and sensor.value is None
    assert sensor.timestamp.tzinfo is UTC
    assert to_sample(rows[2], "comp", manifest.timezone).validity is Validity.SENSOR_FAULT
    with pytest.raises(DatasetError, match="timezone"):
        to_sample(rows[1], "tp2", None)

    selected = query(
        folder, manifest, LIMITS, "2020-02-01T00:00:00", "2020-02-01T00:00:20", ["tp2"], 1
    )
    assert len(selected) == 1 and selected[0]["source_row"] == 1
    assert "tp3" not in selected[0]
    for channel, end, limit in [
        ('tp2" FROM secrets()', "2020-02-01T00:00:20", 1),
        ("tp2", "2020-08-01T00:00:00", 1),
        ("tp2", "2020-02-01T00:00:20", 1001),
    ]:
        with pytest.raises(DatasetError):
            query(folder, manifest, LIMITS, "2020-02-01T00:00:00", end, [channel], limit)

    runner = CliRunner()
    args = ["--data-dir", str(loaded_registry)]
    for command in (
        ["dataset", "fetch", "metropt3"],
        ["dataset", "list"],
        ["dataset", "inspect", "metropt3"],
        ["dataset", "verify", "metropt3"],
        ["replay", "metropt3"],
    ):
        result = runner.invoke(app, [*command, *args])
        assert result.exit_code == 0, result.output
    assert runner.invoke(app, ["dataset", "inspect", "../secret", *args]).exit_code == 2

    first = folder / manifest.parts[0].file
    first.write_bytes(b"damaged")
    with pytest.raises(DatasetError, match="integrity mismatch"):
        open_normalized(loaded_registry)


@pytest.mark.parametrize("value", ["../payload", "/tmp/payload", "folder\\payload", "hidden.csv"])
def test_archive_rejects_unexpected_member(tmp_path: Path, value: str) -> None:
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr(value, b"synthetic")
    with pytest.raises(DatasetError, match="unsafe ZIP"):
        extract(archive, tmp_path)


def test_archive_rejects_symlink(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    member = zipfile.ZipInfo(CSV_MEMBER)
    member.create_system = 3
    member.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr(member, "/tmp/other")
    with pytest.raises(DatasetError, match="unsafe ZIP"):
        extract(archive, tmp_path)


def test_archive_rejects_excessive_compression(tmp_path: Path) -> None:
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as target:
        target.writestr(CSV_MEMBER, b"0" * 300_000)
    with pytest.raises(DatasetError, match="unsafe ZIP"):
        extract(archive, tmp_path)


def test_interrupted_acquisition_is_not_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path.resolve()

    def interrupted(target: Path) -> None:
        target.write_bytes(b"partial data")
        raise ConnectionError("interrupted")

    monkeypatch.setattr("machinarch.telemetry.acquire.download", interrupted)
    with pytest.raises(ConnectionError, match="interrupted"):
        fetch(root)
    assert not (root / "metropt3/raw").exists()
    assert list((root / "metropt3").iterdir()) == []


def test_raw_integrity_error(loaded_registry: Path) -> None:
    path = loaded_registry / "metropt3/raw/source.csv"
    path.write_text("tampered")
    with pytest.raises(DatasetError, match="source.csv"):
        verify_raw(loaded_registry)


def test_interrupted_import_is_not_published(
    loaded_registry: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*args: object) -> None:
        raise OSError("interrupted")

    monkeypatch.setattr("machinarch.telemetry.ingest.parquet", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        ingest(loaded_registry, LIMITS, ImportOptions())
    assert not (loaded_registry / "metropt3/normalized").exists()
    assert [path.name for path in (loaded_registry / "metropt3").iterdir()] == ["raw"]


@pytest.mark.parametrize("problem", ["header", "row", "time", "index", "wide"])
def test_malformed_csv(tmp_path: Path, problem: str) -> None:
    path = tmp_path / "malformed.csv"
    lines = csv_fixture().splitlines()
    match problem:
        case "header":
            lines[0] = lines[0].replace("TP2", "Unexpected")
        case "row":
            lines[1] = lines[1].rsplit(",", 1)[0]
        case "time":
            lines[1] = lines[1].replace("2020-02-01", "2020-02-31")
        case "index":
            lines[1] = "invalid," + lines[1].split(",", 1)[1]
        case _:
            lines[1] += "1" * 5000
    path.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(DatasetError):
        list(source_rows(path))


@pytest.mark.parametrize("identifier", ["index", "Unnamed: 0"])
def test_documented_index_header_variants(tmp_path: Path, identifier: str) -> None:
    path = tmp_path / "variant.csv"
    path.write_text(identifier + csv_fixture(), encoding="utf-8")
    assert len(list(source_rows(path))) == 7


def test_explicit_ambiguous_and_nonexistent_clock() -> None:
    try:
        zone = get_zone("Europe/Lisbon")
    except DatasetError:
        pytest.skip("host IANA timezone database unavailable")
    with pytest.raises(DatasetError, match="ambiguous"):
        clock_seconds("2020-10-25 01:30:00", zone)
    earlier = clock_seconds("2020-10-25 01:30:00", zone, "earlier")
    later = clock_seconds("2020-10-25 01:30:00", zone, "later")
    assert later - earlier == 3600
    with pytest.raises(DatasetError, match="nonexistent"):
        clock_seconds("2020-03-29 01:30:00", zone, "later")


def test_resource_limits_and_allowlist(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="exceeds"):
        stream_digest(io.BytesIO(b"too large"), 4)
    with pytest.raises(ValidationError):
        ImportOptions(flatline_after=1)
    with pytest.raises(DatasetError, match="unsafe"):
        registry(tmp_path / ".." / "foreign")
    text = tmp_path / "other.csv"
    text.write_text("data\n1")
    with engine(LIMITS, tmp_path / "spill", []) as connection:
        assert connection.execute("SELECT current_setting('threads')").fetchone() == (1,)
        assert connection.execute(
            "SELECT current_setting('enable_external_access')"
        ).fetchone() == (False,)
        with pytest.raises(duckdb.PermissionException):
            connection.execute("SELECT * FROM read_csv(?)", [str(text)])


@pytest.mark.parametrize(
    ("comp", "outlet", "expected"),
    [
        (0.0, 1.0, Regime.LOADED),
        (1.0, 0.0, Regime.OFF_OR_OFFLOADED),
        (1.0, 1.0, Regime.UNKNOWN),
        (0.0, 0.0, Regime.UNKNOWN),
        (None, 0.0, Regime.UNKNOWN),
    ],
)
def test_valve_evidence(comp: float | None, outlet: float | None, expected: Regime) -> None:
    assert valve_state(comp, outlet) is expected


@given(st.integers(min_value=-(2**63), max_value=2**63 - 1).filter(lambda v: v not in (0, 1)))
def test_digital_values_are_binary(value: int) -> None:
    from machinarch.telemetry.quality import measurement

    assert measurement(str(value), True, None) == (None, Quality.INVALID_DIGITAL)


@pytest.mark.parametrize(
    "url",
    [
        "http://archive.ics.uci.edu/static/public/791/anything.zip",
        "https://example.com/static/public/791/anything.zip",
        "https://archive.ics.uci.edu/static/public/790/anything.zip",
    ],
)
def test_redirect_refuses_nonofficial_destinations(url: str) -> None:
    from http.client import HTTPMessage

    with pytest.raises(DatasetError, match="redirect rejected"):
        OfficialRedirects().redirect_request(
            Request(DOWNLOAD), io.BytesIO(), 302, "", HTTPMessage(), url
        )


def test_dataset_ingest_cli(loaded_registry: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        app, ["dataset", "ingest", "metropt3", "--data-dir", str(loaded_registry)]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["normalized_rows"] == 7
    result = runner.invoke(
        app, ["dataset", "ingest", "metropt3", "--data-dir", str(loaded_registry)]
    )
    assert result.exit_code == 1
    assert "already exists" in result.stderr


def test_resume_at_tied_parquet_boundary(loaded_registry: Path) -> None:
    from machinarch.learning.pipeline import Data
    from machinarch.learning.protocol import frozen_protocol

    limits = LIMITS.model_copy(update={"max_batch_rows": 3})
    ingest(loaded_registry, limits, ImportOptions())
    data = Data.open("metropt3", frozen_protocol(), limits, loaded_registry)
    rows = list(data.partition("train"))
    assert rows[2].clock == rows[3].clock
    for i, row in enumerate(rows):
        assert list(data.metropt_partition("train", (row.clock, row.source_row))) == rows[i + 1 :]
    with pytest.raises(DatasetError, match="missing replay boundary"):
        list(data.metropt_partition("train", (rows[2].clock, 999)))

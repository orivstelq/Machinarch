# Local streaming contract

## Start and authenticate

Start from a local checkout containing the accepted run artifacts. `machinarch serve --host 127.0.0.1 --port 8765` starts one Uvicorn process. IPv6 `::1` is supported with a bracketed HTTP authority. Interactive documentation is disabled. The server prints the path to a fresh credential file. Read it as a local secret and send its value in `Authorization: Bearer <credential>`. Mutating requests also require `X-Machinarch-Intent: control`. Browser clients use authenticated same-origin fetch for SSE. Use `Content-Type: application/json` on JSON requests.

The service uses the registry under `data/` and `runs/` by default. `--data-dir`, `--runs-dir`, and `--work-dir` are local CLI options. The HTTP API accepts registered identities and has no path parameters representing file locations. Health is public on the exact listening authority. The optional workstation shell and its exact static assets are public on that same authority. API reads and writes require authentication.

## API v1

The [OpenAPI schema](openapi.json) is available on authenticated `GET /api/v1/openapi.json`. Regenerate it with `machinarch serve --write-openapi PATH`.

| Method and path | Behavior |
| --- | --- |
| `GET /healthz` | Process liveness |
| `GET /readyz` | Local transport readiness. Verify artifact availability through the registry or by opening a session. |
| `GET /api/v1/datasets` | Registered dataset identities, normalized integrity identity, clock basis and availability |
| `GET /api/v1/runs` | Verified run summaries with `offset` and `limit` |
| `GET /api/v1/models` | Available detector and run pairs with `offset` and `limit` |
| `GET /api/v1/benchmarks` | List run and comparison IDs, or read a verified saved report with `run` or `comparison`. `fresh=true` requests a run's distinct fresh synthetic report. |
| `GET /api/v1/telemetry` | MetroPT-3 bounded local query with `start`, `end`, comma-separated `channels` and `limit`. Use source-local timestamps for the accepted artifact. |
| `POST /api/v1/replay/sessions` | Open a paused session with `dataset`, optional `run`, `detector`, `partition`, `device`, `speed`, `gap_policy` and a synthetic-only `scenario` |
| `GET /api/v1/replay/sessions/{id}` | State, latest frame, replay generation, cursor and bounded diagnostics |
| `POST /api/v1/replay/sessions/{id}/control` | Control actions described below |
| `GET /api/v1/replay/sessions/{id}/events` | SSE, optionally resumed with `Last-Event-ID` |
| `DELETE /api/v1/replay/sessions/{id}` | Close and release the session |
| `GET /api/v1/replay/sessions/{id}/incidents` | Retained incidents with `offset` and `limit`, newest state for each ID |
| `POST /api/v1/replay/sessions/{id}/incidents/{incident_id}/export` | Publish an evidence bundle for the queried `generation`. Return its ID and row count. |

For example, an open request can contain `{"dataset":"synthetic","speed":"100x"}`. The default demonstration model is the accepted seed 1749 TCN for the requested dataset. `detector="pca"` selects the accepted classical comparison. Explicit saved runs may select MAD, EWMA, PCA, Isolation Forest or TCN when available in the run. `partition` defaults to `test`. CPU is the default. `device="mps"` requires the supported local PyTorch device and a saved neural model.

Run IDs, session IDs, comparison IDs and evidence IDs use 32 lowercase hexadecimal characters. Errors use `{"error":{"code":"invalid_request"}}` with bounded code strings. Missing sessions or incidents use 404. Incompatible local artifacts and stale state use 409. Malformed inputs use 422, capacity and throttling use 429, and full export storage uses 507. The API does not echo rejected values or local paths. Benchmarks retain their saved metric availability and annotation assumptions. Synthetic results and source-local exploratory MetroPT-3 results remain distinct.

### Workstation metadata

Authenticated `GET /api/v1/info` provides API version, registered channel units and available execution devices. `GET /api/v1/replay/sessions` returns the single active session snapshot or null. `GET /api/v1/runs/{id}` projects verified run detail without host paths. Historical telemetry queries optionally accept a paired `after_clock` and `after_row` cursor, exclusive in source-clock and source-row ordering.

## Replay and recovery

- `start` and `resume` run a paused session. `pause` stops delivery at a row boundary. `step` emits one row while paused. `stop` finalizes the observed prefix and closes its iterator.
- Actions may set `speed` to `1x`, `10x`, `100x`, or `unpaced`. `gap_policy="compress"` caps the scheduled delay of a telemetry gap at one nominal scheduling second before speed scaling. Telemetry retains the original delta and gap flag.
- `seek` accepts either `position`, the number of preceding partition observations, or `clock_s`, the source clock coordinate of the desired next observation. Time selection stops at the first record at or after that coordinate. A synthetic fault scenario retains its explicitly injected acquisition order.
- A seek reconstructs the same prefix as replay from the partition boundary, including embargo, detector feature and window history, flatline and regime state, recent drift bins and alarm state. It replaces the session state only on success. The next observation remains undelivered. A failed or cancelled seek keeps the previous position and exposes the failure. A running session pauses for seek. `restart` reconstructs the empty prefix and pauses.
- Each successful seek starts a new generation. Frame sequence and SSE IDs stay monotonic across generations. Incident IDs are scoped to a generation. Sessions live in memory. Recovery after process exit requires a new session and prefix reconstruction.
- Telemetry clocks drive all model and alarm logic. The monotonic host clock schedules playback and measures latency. MetroPT-3 retains the reported civil timestamp and `source_local` clock basis. Synthetic process and fault fixtures carry their own UTC coordinates.

M4 reuses accepted partition settings, including the train-fitted cadence and validation cutoff. It precomputes only the next bounded canonical scoring block. Rows reach the incident machine and clients in order. An inference exception or non-finite result yields an explicit unavailable score while replay can continue. An input or integrity failure terminates delivery in an explicit degraded state.

### Seek checkpoints

Each session starts with an empty in-memory cache. The verified dataset and run, detector, device, scoring limits, drift reference, partition and fault scenario stay fixed for its lifetime. Speed changes affect only delivery. Restart returns to the empty prefix and keeps compatible checkpoints. Closing the session releases them.

Playback and seek reconstruction save state after the last delivered or reconstructed row of each scoring block. Up to 32 block boundaries and two additional mid-block seek destinations are retained. Each group evicts its oldest insertion first. A seek stages changes in a separate bounded copy, sharing existing snapshots until it succeeds. Failure or cancellation discards staged changes. Inference failures and non-finite scores prevent caching the affected prefix.

A position seek starts at the greatest retained position at or before the target. For clock seeks every consumed clock must be strictly below the target, including clocks before an acquisition regression. A miss starts at the partition boundary. Skipped rows update detector, drift and incident state without publishing events. Export still reads the original prefix independently.

The incident machine, counters, recent drift bins and retained incidents describe the consumed position. The causal feature ring, warm-up, flatline streaks, valve state and reader key describe the end of the scored block. A mid-block snapshot also retains the undelivered suffix of that one block so that inference groups and threshold decisions stay unchanged. Snapshots exclude consumed telemetry, fitted models and open readers. MetroPT-3 resumes by locating the saved clock and source row in the verified parts. Seeded synthetic readers regenerate inputs in acquisition order up to the offset without rescoring them.

## SSE v1

A durable event has a decimal SSE `id`, a typed `event` and one JSON `data` line. Every envelope carries `version`, `session_id`, `type` and a structured `data` object. Clients can use the telemetry frame's generation, position and monotonic sequence to relate events to snapshots.

| Type | Payload |
| --- | --- |
| `session_status` | Status, delivered position, generation and speed |
| `telemetry` | One observation with clock and source row, validity by channel, causal quality flags, regime, detector and artifact identity, frozen threshold, nullable score and reason, attribution, and incident state |
| `anomaly_score` | Position, score and threshold for an exceedance. All score states also appear in telemetry. |
| `incident` | Confirmed or closing incident and generation. A later update can extend or reopen the same provisional incident. |
| `incident_finalized` | Final confirmed interval with generation |
| `data_quality` | Position, source row, reasons, gap and flatline flags |
| `drift` | Advisory training-referenced input and score diagnostics by regime |
| `replay_completion` | Last observed position |
| `error` | Stable error code and, where available, the failing replay position |
| `heartbeat` | Empty payload during idle delivery |

Resume with the last fully handled `Last-Event-ID`. New clients without a cursor begin at the oldest retained event. A cursor older than the retained range returns HTTP 409 with `resync_required`. A connected slow consumer can receive a terminal SSE error of the same code and must fetch a fresh session snapshot before following its latest `event_cursor`. An out-of-band terminal SSE error and idle heartbeats have no event ID and consume no slot. An OS socket buffer can delay when a slow client receives the terminal error. The event journal shares one bounded buffer across clients, and slow sockets do not block replay. Responses disable caching and request unbuffered forwarding.

## Incidents

The high threshold uses strict exceedance. A consecutive high run becomes a candidate immediately and confirms only when both persistence and minimum dwell are satisfied. Confirmation is the incident start. The lower hysteresis boundary uses inclusive comparison and extends the observed end while the score remains high enough.

An excursion enters closing when it leaves hysteresis. It can merge with a later confirmation inside the configured merge horizon. The merged result keeps the original start and extends the end. A separate confirmation inside cooldown is suppressed. A gap, unscorable row, stop or end of stream finalizes a pending incident. A closing incident finalizes once the telemetry watermark passes its merge horizon. Closing and merging preserve the accepted offline records. The current end is visible in incident snapshots and each close, confirmation or finalization event.

## Evidence format v1

Bundles publish atomically below `artifacts/streaming/exports/` by default. A confirmed or finalized incident can be exported while retained. The export reconstructs the frozen prefix and includes the observed interval from confirmation through its current end. Long intervals exceeding the row or byte budget fail explicitly. Bundles contain these files.

- `incident.json` records identity, generation, confirmed interval, dataset provenance, model file digests, model commit, protocol digest, frozen threshold and policy, configuration hash, clock assumption and runtime versions.
- `telemetry.jsonl` contains selected, normalized telemetry rows with scores, attribution and quality flags.
- `VERIFY.txt` explains verification and telemetry credit.
- `manifest.json` hashes the three other files.

Run `machinarch incident verify BUNDLE_DIRECTORY`. The verifier checks the exact inventory, file bounds, hashes and metadata, configuration digest and row accounting. SHA-256 verifies content relative to a trusted manifest. MetroPT-3 is attributed through the UCI source record and its CC BY 4.0 terms. [Dataset citation and license](datasets.md)

## Limits

| Boundary | Limit |
| --- | --- |
| Active sessions and model cache | One session with one validated model. One processing worker. |
| Replay and reconstruction | Two million rows and six wall-clock hours per session. Seek and export check a 180 s deadline at bounded row boundaries. |
| Inference | Accepted run resource limit, at most 8,192 source rows per scoring block and 256 neural windows per call. CPU numerical pools use one thread. |
| Requests | 12 concurrent HTTP requests, including at most four SSE streams. 8 KiB body, 8 KiB request headers, 1 KiB query and 2 MiB structured response. |
| SSE | 256 retained events of at most 16 KiB each. Idle heartbeat every 10 s. No per-client telemetry queue. |
| Registry and telemetry | Inspect at most 256 entries per registry and at most 32 per page. Telemetry queries cover at most 31 days, with up to 256 returned rows. |
| Incidents | Retain the most recent 128 per replay generation. |
| Drift | Two stable regimes, three analog features plus score, up to 4,096 training samples per regime and 512 recent samples per monitored series. Up to 32 local profiles. |
| Exports | Up to 512 rows and 1 MiB per bundle, 32 local bundles. Staging entries count toward capacity. |
| DuckDB | Accepted worker and memory limits plus a 512 MiB spill cap for each open reader. A seek can temporarily hold its current reader and replacement reader. |

These are application and engine bounds. The process also uses memory for libraries, read buffers, interpreter objects, and the retained ASGI and OS transport state. RSS is measured independently. [Local security model](security.md)

## Reproduce the local parity check

Run these commands against the accepted local registry. Use each of `mad`, `ewma`, `pca`, `isolation-forest`, and `tcn-autoencoder` as `DETECTOR`.

```sh
machinarch stream metropt3 --detector DETECTOR --verify-offline
machinarch stream metropt3 --detector DETECTOR --profile --limit 2000000
machinarch stream metropt3 --detector tcn-autoencoder --batch-rows 512 --verify-offline
machinarch stream synthetic --detector tcn-autoencoder --verify-offline
```

The parity report compares the saved score files and finalized incident records and reports logical hashes separately from toleranced comparisons. `--profile` measures the cursor without per-row terminal output. [Measured local results](evaluation.md#m4-online-and-offline-parity)

[Workstation usage, packaging and browser limits](workstation.md)

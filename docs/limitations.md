# Known limitations

- Machinarch is experimental analytical software. It has no industrial safety certification, equipment control, verified failure probabilities, or remaining useful life prediction.
- MetroPT-3 is one primary real-world dataset from one train compressor. It has four documented air-leak intervals with unresolved clock and endpoint alignment. Its real-data event matches are conditional on the explicit source-local assumption. Observed alarms outside reported intervals have unknown truth status.
- The original and fresh synthetic comparisons describe the same generator family. Known injected events support synthetic evaluation. High average precision does not establish detection reliability on industrial equipment.
- The service supports one active replay session. Cold seeks and seeks before the oldest usable checkpoint still reconstruct the full prefix. A nearby seek can also require scoring another complete block.
- Browser history is bounded. Expired SSE cursors trigger reconciliation with current state and an explicit history discontinuity.
- Drift diagnostics compare observed distributions to training references. They are advisory.
- Browser verification covers Chromium. The client uses modern browser features and Canvas rendering. The largest lazy chart chunk is approximately 0.60 MB before compression.
- CPU is the default. Optional Apple MPS can produce floating-point differences. The verified synthetic comparison retained the same threshold decisions and incidents.
- Model and manifest hashes establish integrity relative to a trusted manifest. They do not establish publisher authenticity.
- Machinarch trademark clearance remains unverified.

[Security and trust model](security.md) · [Evaluation protocol](evaluation.md)

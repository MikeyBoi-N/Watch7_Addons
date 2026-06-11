# Vesper Data Contract

**Contract version:** `1.0.0`
**Status:** FROZEN for the 1.x line. Additive changes bump the minor version; breaking
changes bump the major version and require a migration note in this file.

This document is the spine of the whole project. The watch app, the Android companion, the
Python DSP backend, and the dashboard are all built independently against the schemas defined
here. If code and this document disagree, **this document wins** until it is deliberately revised.

The machine-readable companions to this document live in [`/schema`](../schema):

| File | Describes |
|---|---|
| [`wire-envelope.schema.json`](../schema/wire-envelope.schema.json) | The NDJSON messages the **watch streams to the companion**. |
| [`manifest.schema.json`](../schema/manifest.schema.json) | The `manifest.json` at the root of an **on-disk session archive**. |
| [`stream-schemas.json`](../schema/stream-schemas.json) | The **column layout** of each CSV signal stream inside an archive. |
| [`capability-report.schema.json`](../schema/capability-report.schema.json) | The **Milestone 0** capability probe output (`§7`). |

The Python implementation of these models is in
[`backend/vesper/contract`](../backend/vesper/contract); the Kotlin mirror is in
[`android/contract`](../android/contract). Both modules pin `CONTRACT_VERSION = "1.0.0"`.

---

## 1. The three hops

```
  ┌─────────────┐   NDJSON envelopes      ┌──────────────┐   session archive (.zip)   ┌──────────────┐
  │  Wear OS     │  (batched, §3)          │  Android      │  (HTTP POST or file drop) │  Python DSP   │
  │  watch app   │ ──────────────────────► │  companion    │ ────────────────────────► │  backend      │
  │ (streams)    │   Wearable Data Layer   │ (assembles)   │   §4 archive format        │ (computes)    │
  └─────────────┘                          └──────────────┘                            └──────────────┘
        │                                         │                                           │
   raw sensor events                       buffers + frames                            artifact rejection,
   + SDK quality index                     into archive                                HRV / vascular / PTT
```

Design rules that the contract enforces:

- **The watch streams; it does not compute.** No DSP, no filtering, no artifact *rejection*
  on-watch. The watch attaches the Samsung SDK signal-quality index to each sample and
  forwards everything. (See `quality` / `status` in `§5`.)
- **Artifact rejection is host-side.** The backend decides what to drop, using the quality
  index the watch carried plus its own heuristics. The archive therefore contains *raw*
  samples, including bad ones, with quality preserved. Nothing is silently discarded upstream.
- **Provenance is carried end to end.** Every archive records what device produced it, which
  SDK/tracker types were used, the contract version, and a per-stream integrity hash, so the
  backend can refuse or flag data it does not understand.
- **Outputs are non-clinical.** Wrist reflectance PPG does not support clinical absolutes
  (see [README](../README.md) and `docs/architecture.md`). Provenance and a `clinical: false`
  flag ride through to every computed metric.

---

## 2. Clocks and timestamps (read this before anything else)

Two clocks exist on the watch, and conflating them silently corrupts every interval metric:

- **`t_mono_ns`** — a monotonic, strictly increasing timestamp in **nanoseconds**, taken from
  the Android sensor event timeline (`SensorEvent.timestamp` / `elapsedRealtimeNanos`). This is
  the **only** clock used for *spacing between samples* (IBI, PPG sampling interval, PTT). It is
  immune to wall-clock adjustments (NTP steps, DST, manual changes). It has **no defined zero** —
  it is meaningful only as differences within one session.
- **`t_unix_ms`** — wall-clock milliseconds since the Unix epoch, used only to *anchor* a session
  in real time (for the dashboard's "last Tuesday" axis).

The mapping between them is recorded **once per session** in the manifest's `clock` block
(`§4`), as an anchor pair `(anchor_mono_ns, anchor_unix_ms)` captured at session start. To get
the wall-clock time of any sample:

```
sample_unix_ms = anchor_unix_ms + (sample.t_mono_ns - anchor_mono_ns) / 1e6
```

**All per-sample timestamps in every CSV stream are `t_mono_ns`.** Never store wall-clock time
per sample; it is reconstructed from the anchor when needed.

> UNVERIFIED — device behaviour: whether the Samsung SDK delivers PPG `DataPoint` timestamps on
> the `elapsedRealtimeNanos` base or a tracker-internal base must be confirmed on hardware
> (Milestone 0). If it is a different base, the companion must still record the anchor against
> the *same* base the samples use. TODO: confirm and note the base in the manifest `clock.source`.

---

## 3. Watch → companion: the wire envelope (NDJSON)

The watch sends **newline-delimited JSON** — one JSON object per line, one object per message —
over the Wearable Data Layer (e.g. `ChannelClient` for the bulk stream, `MessageClient` for
control). Messages are **batched**: the watch buffers sensor events and flushes a frame of many
samples at once to keep the radio asleep between bursts (critical for overnight battery).

Each line is an **envelope**:

```json
{ "v": "1.0.0", "type": "<message type>", "session_id": "<uuid>", "seq": 1234, "payload": { ... } }
```

| Field | Type | Notes |
|---|---|---|
| `v` | string | Contract version. Receiver rejects unknown **major** versions. |
| `type` | enum | `session_start` \| `samples` \| `event` \| `session_end` \| `heartbeat`. |
| `session_id` | string (uuid) | Stable for the whole session. |
| `seq` | integer | Monotonic per session, gap-detectable (the companion can request resend / flag loss). |
| `payload` | object | Shape depends on `type` — see below. |

**`session_start`** carries the device + session metadata and the clock anchor (mirrors the
manifest header in `§4`). **`session_end`** carries final counts so the companion can verify
nothing was lost. **`samples`** carries one stream's worth of a batch:

```json
{ "type": "samples", "session_id": "…", "seq": 42,
  "payload": {
    "stream": "ppg",
    "columns": ["t_mono_ns", "ppg_green", "ppg_red", "ppg_ir", "quality", "status"],
    "rows": [
      [123456789000, 13520, 8110, 9004, 0.94, "GOOD"],
      [123456799000, 13533, 8121, 9010, 0.94, "GOOD"]
    ]
  } }
```

`columns` MUST be a prefix-compatible subset of the canonical column list for that stream in
[`stream-schemas.json`](../schema/stream-schemas.json). Sending columns by name (not position)
lets the watch omit channels it doesn't have without breaking the parser. The full JSON Schema
is [`wire-envelope.schema.json`](../schema/wire-envelope.schema.json).

> The wire format is deliberately the *same tabular shape* as the on-disk CSV streams, so the
> companion's job is mostly "append rows to the right stream file," not "transcode."

---

## 4. On-disk session archive

The unit of exchange between companion and backend is a **session archive**: a single ZIP named

```
vesper-session-<session_id>.zip
```

containing:

```
manifest.json          # session + device metadata, stream index, clock anchor, integrity (§4)
ppg.csv.gz             # raw PPG stream            (gzip CSV, columns per stream-schemas.json)
ibi.csv.gz             # inter-beat intervals      (optional but normally present)
acc.csv.gz             # accelerometer             (optional; motion context for artifact rejection)
ecg.csv.gz             # ECG                       (optional; only when a spot ECG was captured)
skin_temp.csv.gz       # skin temperature          (optional overlay)
spo2.csv.gz            # SpO2 / perfusion          (optional overlay)
```

Rationale for **gzip-compressed CSV** as the canonical stream format: it is language-neutral
(Kotlin writes it with the stdlib; Python/pandas read it fast), streamable (the companion can
append rows as they arrive and gzip at flush), human-inspectable, and free of a binary
serialization dependency on either side. Overnight PPG at ~25–100 Hz compresses well. (Parquet
was considered and rejected: it would force a `pyarrow`-class dependency into the Kotlin writer.)

### 4.1 `manifest.json`

```json
{
  "contract_version": "1.0.0",
  "session_id": "f1c2…",
  "subject_id": "self",
  "device": {
    "model": "SM-L310",
    "model_name": "Galaxy Watch 7",
    "os": "Wear OS 5 / One UI Watch 6",
    "sdk": { "name": "samsung-health-sensor", "version": "1.3.0" },
    "app_version": "0.1.0"
  },
  "clock": {
    "source": "elapsedRealtimeNanos",
    "anchor_mono_ns": 123450000000,
    "anchor_unix_ms": 1749500000000,
    "timezone": "Europe/Berlin"
  },
  "session": {
    "kind": "overnight",
    "started_unix_ms": 1749500000000,
    "ended_unix_ms":   1749528800000,
    "notes": "free text, optional"
  },
  "streams": [
    {
      "name": "ppg",
      "file": "ppg.csv.gz",
      "tracker": "PPG_CONTINUOUS",
      "sample_rate_hz": 25,
      "channels": ["ppg_green", "ppg_red", "ppg_ir"],
      "rows": 720000,
      "sha256": "…",
      "quality_source": "samsung_sdk"
    },
    {
      "name": "ibi",
      "file": "ibi.csv.gz",
      "tracker": "PPG_CONTINUOUS",
      "rows": 28800,
      "sha256": "…",
      "quality_source": "samsung_sdk"
    }
  ],
  "provenance": {
    "clinical": false,
    "capture_app": "vesper-wear",
    "milestone0_ref": "capability-report uuid, if available"
  }
}
```

Full schema: [`manifest.schema.json`](../schema/manifest.schema.json). The `sha256` of each
stream is computed over the **uncompressed** CSV bytes, so re-gzipping does not invalidate it.

### 4.2 Stream column layouts

Defined once, machine-readably, in [`stream-schemas.json`](../schema/stream-schemas.json).
Summary:

**`ppg`** — raw photoplethysmography. One row per sample.

| Column | Type | Unit | Notes |
|---|---|---|---|
| `t_mono_ns` | int64 | ns | Monotonic sample time (`§2`). |
| `ppg_green` | int32 | ADC counts | Primary channel (HR). Always present. |
| `ppg_red` | int32 | ADC counts | Optional (present iff streamed). |
| `ppg_ir` | int32 | ADC counts | Optional. |
| `quality` | float32 | 0..1 | Samsung SDK signal-quality index, normalized (`§5`). |
| `status` | enum | — | `GOOD` \| `LOW_QUALITY` \| `MOTION` \| `OFF_WRIST` \| `UNKNOWN`. |

> The violet / UV / blue / yellow channels are **deliberately absent** from this contract.
> They are not exposed by the public Samsung Health Sensor SDK. Reaching them is the entire
> subject of Pillar 2 ([antioxidant-spike.md](antioxidant-spike.md)) and is **not** part of the
> frozen 1.x contract. If Pillar 2 ever yields host-readable multispectral samples, they get a
> *new, separately-versioned* stream — they do not retrofit into `ppg`.

**`ibi`** — inter-beat intervals (from the SDK HR/IBI tracker, computed on-watch by Samsung, not
by us).

| Column | Type | Unit | Notes |
|---|---|---|---|
| `t_mono_ns` | int64 | ns | Time of the beat that *closes* the interval. |
| `ibi_ms` | float32 | ms | The interval. |
| `status` | enum | — | SDK IBI status; non-`GOOD` intervals are candidates for host-side rejection. |

**`acc`** — accelerometer (motion context only).

| Column | Type | Unit |
|---|---|---|
| `t_mono_ns` | int64 | ns |
| `acc_x`,`acc_y`,`acc_z` | float32 | m/s² |

**`ecg`** — ECG (only when a spot measurement was taken; on-demand, never overnight).

| Column | Type | Unit | Notes |
|---|---|---|---|
| `t_mono_ns` | int64 | ns | |
| `ecg_uv` | float32 | µV | |
| `lead_off` | int8 | bool | 1 if lead-off detected. |

`skin_temp` (`temp_c`) and `spo2` (`spo2_pct`, `perfusion`) follow the same `t_mono_ns + value`
pattern; see the JSON file for exact columns.

---

## 5. Quality and status semantics

The Samsung Health Sensor SDK exposes a per-sample / per-window **signal-quality index** and a
**status** for several trackers. The contract normalizes these into:

- **`quality`**: a float in `[0, 1]`, higher is better. The raw SDK value is mapped to this
  range by the watch app; the mapping it used is recorded in the manifest's stream entry
  (`quality_source`). > UNVERIFIED: the exact SDK field, scale, and direction must be confirmed
  on hardware (Milestone 0). TODO: pin the mapping once observed.
- **`status`**: a small closed enum (`GOOD | LOW_QUALITY | MOTION | OFF_WRIST | UNKNOWN`) the
  watch derives from SDK status flags. `OFF_WRIST` and `MOTION` are strong hints to the
  host-side artifact rejector but never cause on-watch dropping.

The backend's artifact rejection (`backend/vesper/dsp/artifact.py`) consumes `quality` + `status`
**plus** its own signal heuristics. The contract's job is only to *carry* the SDK's opinion
faithfully, not to act on it.

---

## 6. Versioning & compatibility

- Receivers compare the **major** version. Same major ⇒ accept (ignore unknown additive fields).
  Different major ⇒ reject with a clear error.
- Adding an **optional** stream, an **optional** column at the end of a stream, or an optional
  manifest field is a **minor** bump.
- Renaming/removing/reordering columns, changing a unit, or changing clock semantics is a
  **major** bump and a migration note here.
- The single source of truth for the current version is `CONTRACT_VERSION` in
  [`backend/vesper/contract/__init__.py`](../backend/vesper/contract/__init__.py); the Kotlin
  and schema copies must match and are checked in tests / CI where possible.

---

## 7. Capability report (Milestone 0)

Before any of the above can be trusted, the watch must tell us what it actually supports. The
capability probe (`§E` of the build, [android/wear](../android/wear)) emits a
**capability report** conforming to
[`capability-report.schema.json`](../schema/capability-report.schema.json):

```json
{
  "contract_version": "1.0.0",
  "generated_unix_ms": 1749500000000,
  "device": { "model": "SM-L310", "model_name": "Galaxy Watch 7", "os": "…" },
  "trackers": [
    { "type": "PPG_CONTINUOUS", "available": true,  "sample_rates_hz": [25],
      "value_keys": ["PPG_GREEN", "PPG_RED", "PPG_IR"] },
    { "type": "ECG",            "available": false, "reason": "not reported by HealthTrackingService" }
  ]
}
```

This report is **ground truth** for what `§4`/`§5` may contain on a given unit. Until it exists,
every per-device claim in this contract is marked UNVERIFIED. The host-side parser is
[`backend/vesper/io/capability.py`](../backend/vesper/io/capability.py).

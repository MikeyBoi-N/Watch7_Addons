"""Python mirror of the Vesper data contract (see docs/data-contract.md, schema/).

This module is the single source of truth for the contract *in Python*. A test
(`tests/test_contract.py`) asserts that the column specs and enums here stay in lock-step with
the language-neutral JSON in `/schema`, so the two cannot silently drift.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any

import numpy as np

CONTRACT_VERSION = "1.0.0"


def contract_major(version: str) -> int:
    return int(version.split(".", 1)[0])


def is_compatible(version: str) -> bool:
    """Same-major versions are accepted (additive minor/patch changes are forward-compatible)."""
    return contract_major(version) == contract_major(CONTRACT_VERSION)


class Status(str, Enum):
    GOOD = "GOOD"
    LOW_QUALITY = "LOW_QUALITY"
    MOTION = "MOTION"
    OFF_WRIST = "OFF_WRIST"
    UNKNOWN = "UNKNOWN"


STATUS_VALUES = [s.value for s in Status]


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str  # numpy-ish dtype name, or "enum:status"
    unit: str = ""
    required: bool = False

    @property
    def numpy_dtype(self) -> str:
        return "U16" if self.dtype.startswith("enum:") else self.dtype


# Canonical column layout per stream. MUST match schema/stream-schemas.json (checked in tests).
STREAM_SCHEMAS: dict[str, list[Column]] = {
    "ppg": [
        Column("t_mono_ns", "int64", "ns", True),
        Column("ppg_green", "int32", "adc_counts", True),
        Column("ppg_red", "int32", "adc_counts", False),
        Column("ppg_ir", "int32", "adc_counts", False),
        Column("quality", "float32", "ratio_0_1", False),
        Column("status", "enum:status", "", False),
    ],
    "ibi": [
        Column("t_mono_ns", "int64", "ns", True),
        Column("ibi_ms", "float32", "ms", True),
        Column("status", "enum:status", "", False),
    ],
    "acc": [
        Column("t_mono_ns", "int64", "ns", True),
        Column("acc_x", "float32", "m/s^2", True),
        Column("acc_y", "float32", "m/s^2", True),
        Column("acc_z", "float32", "m/s^2", True),
    ],
    "ecg": [
        Column("t_mono_ns", "int64", "ns", True),
        Column("ecg_uv", "float32", "uV", True),
        Column("lead_off", "int8", "bool", False),
    ],
    "skin_temp": [
        Column("t_mono_ns", "int64", "ns", True),
        Column("temp_c", "float32", "degC", True),
    ],
    "spo2": [
        Column("t_mono_ns", "int64", "ns", True),
        Column("spo2_pct", "float32", "percent", True),
        Column("perfusion", "float32", "ratio", False),
    ],
}

STREAM_NAMES = list(STREAM_SCHEMAS.keys())


# --------------------------------------------------------------------------- manifest dataclasses


@dataclass
class SdkInfo:
    name: str = "samsung-health-sensor"
    version: str = ""


@dataclass
class DeviceInfo:
    model: str = "UNVERIFIED"          # e.g. SM-L310 — must be read from the unit (Milestone 0)
    model_name: str = "Galaxy Watch 7"
    os: str = ""
    sdk: SdkInfo = field(default_factory=SdkInfo)
    app_version: str = ""


@dataclass
class ClockAnchor:
    """Maps the monotonic sample clock to wall time. See docs/data-contract.md §2."""

    source: str = "elapsedRealtimeNanos"
    anchor_mono_ns: int = 0
    anchor_unix_ms: int = 0
    timezone: str = ""

    def mono_to_unix_ms(self, t_mono_ns: np.ndarray | int) -> np.ndarray | float:
        return self.anchor_unix_ms + (np.asarray(t_mono_ns) - self.anchor_mono_ns) / 1e6


@dataclass
class SessionInfo:
    kind: str = "overnight"  # overnight | spot | adhoc
    started_unix_ms: int = 0
    ended_unix_ms: int | None = None
    notes: str = ""


@dataclass
class StreamInfo:
    name: str
    file: str
    rows: int
    sha256: str = ""
    tracker: str | None = None
    sample_rate_hz: float | None = None
    channels: list[str] | None = None
    quality_source: str | None = None


@dataclass
class Provenance:
    clinical: bool = False  # always False; wrist reflectance PPG is non-clinical
    capture_app: str = "vesper"
    milestone0_ref: str | None = None


@dataclass
class Manifest:
    session_id: str
    device: DeviceInfo
    clock: ClockAnchor
    session: SessionInfo
    streams: list[StreamInfo] = field(default_factory=list)
    provenance: Provenance = field(default_factory=Provenance)
    subject_id: str = "self"
    contract_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # asdict turns ended_unix_ms=None etc. into None; drop Nones from optional spots.
        if d["session"].get("ended_unix_ms") is None:
            d["session"].pop("ended_unix_ms")
        for s in d["streams"]:
            for k in ("tracker", "sample_rate_hz", "channels", "quality_source"):
                if s.get(k) is None:
                    s.pop(k)
        if d["provenance"].get("milestone0_ref") is None:
            d["provenance"].pop("milestone0_ref")
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Manifest":
        if not is_compatible(d.get("contract_version", "0.0.0")):
            raise ValueError(
                f"incompatible contract major version: archive={d.get('contract_version')} "
                f"reader={CONTRACT_VERSION}"
            )
        dev = d.get("device", {})
        sdk = dev.get("sdk", {}) or {}
        device = DeviceInfo(
            model=dev.get("model", "UNVERIFIED"),
            model_name=dev.get("model_name", ""),
            os=dev.get("os", ""),
            sdk=SdkInfo(name=sdk.get("name", ""), version=sdk.get("version", "")),
            app_version=dev.get("app_version", ""),
        )
        clk = d.get("clock", {})
        clock = ClockAnchor(
            source=clk.get("source", "elapsedRealtimeNanos"),
            anchor_mono_ns=int(clk.get("anchor_mono_ns", 0)),
            anchor_unix_ms=int(clk.get("anchor_unix_ms", 0)),
            timezone=clk.get("timezone", ""),
        )
        ses = d.get("session", {})
        session = SessionInfo(
            kind=ses.get("kind", "overnight"),
            started_unix_ms=int(ses.get("started_unix_ms", 0)),
            ended_unix_ms=ses.get("ended_unix_ms"),
            notes=ses.get("notes", ""),
        )
        streams = [
            StreamInfo(
                name=s["name"],
                file=s["file"],
                rows=int(s["rows"]),
                sha256=s.get("sha256", ""),
                tracker=s.get("tracker"),
                sample_rate_hz=s.get("sample_rate_hz"),
                channels=s.get("channels"),
                quality_source=s.get("quality_source"),
            )
            for s in d.get("streams", [])
        ]
        prov = d.get("provenance", {})
        provenance = Provenance(
            clinical=bool(prov.get("clinical", False)),
            capture_app=prov.get("capture_app", "vesper"),
            milestone0_ref=prov.get("milestone0_ref"),
        )
        return cls(
            session_id=d["session_id"],
            device=device,
            clock=clock,
            session=session,
            streams=streams,
            provenance=provenance,
            subject_id=d.get("subject_id", "self"),
            contract_version=d.get("contract_version", CONTRACT_VERSION),
        )


# --------------------------------------------------------------------------- runtime stream/session


class Stream:
    """In-memory view of one signal stream: a dict of column-name -> numpy array, all same length."""

    def __init__(self, name: str, columns: dict[str, np.ndarray]):
        if name not in STREAM_SCHEMAS:
            raise ValueError(f"unknown stream {name!r}; expected one of {STREAM_NAMES}")
        lengths = {len(v) for v in columns.values()}
        if len(lengths) > 1:
            raise ValueError(f"stream {name!r} columns have mismatched lengths: {lengths}")
        self.name = name
        self.columns = columns

    def __len__(self) -> int:
        return len(self.t_mono_ns) if "t_mono_ns" in self.columns else 0

    def __contains__(self, key: str) -> bool:
        return key in self.columns

    def __getitem__(self, key: str) -> np.ndarray:
        return self.columns[key]

    @property
    def t_mono_ns(self) -> np.ndarray:
        return self.columns["t_mono_ns"]

    @property
    def t_s(self) -> np.ndarray:
        """Sample times in seconds relative to the first sample (for DSP convenience)."""
        t = self.columns["t_mono_ns"].astype(np.float64)
        return (t - t[0]) / 1e9 if len(t) else t

    def estimate_fs(self) -> float:
        """Median sampling rate (Hz) inferred from timestamps."""
        t = self.columns["t_mono_ns"].astype(np.float64)
        if len(t) < 2:
            return float("nan")
        dt = np.diff(t) / 1e9
        dt = dt[dt > 0]
        return float(1.0 / np.median(dt)) if len(dt) else float("nan")


@dataclass
class Session:
    """A loaded session: manifest + its streams. The unit the DSP operates on."""

    manifest: Manifest
    streams: dict[str, Stream] = field(default_factory=dict)

    def __getitem__(self, name: str) -> Stream:
        return self.streams[name]

    def __contains__(self, name: str) -> bool:
        return name in self.streams

    def get(self, name: str) -> Stream | None:
        return self.streams.get(name)


def new_session_id() -> str:
    return str(uuid.uuid4())


def now_unix_ms() -> int:
    return int(time.time() * 1000)

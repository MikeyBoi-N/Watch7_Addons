"""Host-side parser for the Milestone 0 capability report (schema/capability-report.schema.json).

This report is ground truth for what a specific Watch 7 unit exposes (data-contract §7). Until it
exists for your unit, every per-device claim elsewhere is UNVERIFIED.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vesper.contract import is_compatible


@dataclass
class TrackerCapability:
    type: str
    available: bool
    sample_rates_hz: list[float] = field(default_factory=list)
    value_keys: list[str] = field(default_factory=list)
    reason: str | None = None


@dataclass
class CapabilityReport:
    contract_version: str
    generated_unix_ms: int
    device: dict[str, Any]
    trackers: list[TrackerCapability]

    def get(self, tracker_type: str) -> TrackerCapability | None:
        for t in self.trackers:
            if t.type == tracker_type:
                return t
        return None

    def is_available(self, tracker_type: str) -> bool:
        t = self.get(tracker_type)
        return bool(t and t.available)

    def available_types(self) -> list[str]:
        return [t.type for t in self.trackers if t.available]

    def summary(self) -> str:
        lines = [
            f"Device: {self.device.get('model_name', '?')} ({self.device.get('model', '?')})",
            f"Trackers ({len(self.trackers)}):",
        ]
        for t in sorted(self.trackers, key=lambda x: (not x.available, x.type)):
            mark = "✓" if t.available else "✗"
            extra = ""
            if t.available:
                if t.sample_rates_hz:
                    extra += f" @ {t.sample_rates_hz} Hz"
                if t.value_keys:
                    extra += f" keys={t.value_keys}"
            elif t.reason:
                extra += f" ({t.reason})"
            lines.append(f"  {mark} {t.type}{extra}")
        return "\n".join(lines)


def parse_capability_report(data: dict[str, Any]) -> CapabilityReport:
    version = data.get("contract_version", "0.0.0")
    if not is_compatible(version):
        raise ValueError(f"incompatible capability report contract version: {version}")
    trackers = [
        TrackerCapability(
            type=t["type"],
            available=bool(t["available"]),
            sample_rates_hz=list(t.get("sample_rates_hz", [])),
            value_keys=list(t.get("value_keys", [])),
            reason=t.get("reason"),
        )
        for t in data.get("trackers", [])
    ]
    return CapabilityReport(
        contract_version=version,
        generated_unix_ms=int(data.get("generated_unix_ms", 0)),
        device=data.get("device", {}),
        trackers=trackers,
    )


def load_capability_report(path: str | Path) -> CapabilityReport:
    return parse_capability_report(json.loads(Path(path).read_text(encoding="utf-8")))

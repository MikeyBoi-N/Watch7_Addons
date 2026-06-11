"""Loader for the GalaxyPPG public dataset, adapted into a Vesper `Session`.

GalaxyPPG (Kaist-ICLab, *Scientific Data* 2025): wrist PPG from a **Galaxy Watch 5** (NOT a Watch
7 — important for the validity story) collected via the Samsung Health Sensor SDK, with Empatica
E4 and a Polar H10 chest ECG as references. 24 participants. It is the best public corpus of
"Galaxy-Watch-shaped" wrist PPG to calibrate the pipeline against before trusting real Watch 7
captures (notes §5/§6).

Layout (per the dataset README):  <root>/data/P01/GalaxyWatch/<sensor>.csv  (+ PolarH10, E4)

> UNVERIFIED — exact filenames and column headers are not pinned in this repo (the dataset is not
> vendored). The defaults below follow the documented structure; override via GalaxyPPGConfig once
> you have the data in hand. TODO: pin column names against the real CSVs and add a regression test.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vesper.contract import (
    ClockAnchor,
    DeviceInfo,
    Manifest,
    Provenance,
    SdkInfo,
    Session,
    SessionInfo,
    Stream,
    StreamInfo,
)


@dataclass
class GalaxyPPGConfig:
    watch_dir: str = "GalaxyWatch"
    ecg_dir: str = "PolarH10"
    ppg_file_candidates: list[str] = field(default_factory=lambda: ["PPG.csv", "ppg.csv", "BVP.csv"])
    ecg_file_candidates: list[str] = field(default_factory=lambda: ["ECG.csv", "ecg.csv"])
    # Column names. UNVERIFIED — adjust to the real headers.
    ppg_time_col_candidates: list[str] = field(default_factory=lambda: ["timestamp", "time", "ts", "unix_ts"])
    ppg_value_col_candidates: list[str] = field(default_factory=lambda: ["ppg", "green", "PPG", "ppg_green", "bvp"])
    ecg_time_col_candidates: list[str] = field(default_factory=lambda: ["timestamp", "time", "ts"])
    ecg_value_col_candidates: list[str] = field(default_factory=lambda: ["ecg", "ECG", "value"])
    time_unit: str = "ms"  # "ms" | "s" | "ns" — how the dataset timestamps are scaled
    fs_ppg_hint: float = 25.0


def _read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        rows = [r for r in reader if r]
    if not rows:
        return header, np.empty((0, len(header)))
    data = np.array(rows, dtype=object)
    return header, data


def _pick(header: list[str], candidates: list[str]) -> int:
    lower = [h.strip().lower() for h in header]
    for cand in candidates:
        if cand.lower() in lower:
            return lower.index(cand.lower())
    return -1


def _find_file(folder: Path, candidates: list[str]) -> Path | None:
    for name in candidates:
        p = folder / name
        if p.exists():
            return p
    # last resort: first csv whose name contains any candidate stem
    if folder.exists():
        for p in folder.glob("*.csv"):
            if any(c.split(".")[0].lower() in p.stem.lower() for c in candidates):
                return p
    return None


def _to_mono_ns(t: np.ndarray, unit: str) -> np.ndarray:
    t = t.astype(np.float64)
    scale = {"ms": 1e6, "s": 1e9, "ns": 1.0}[unit]
    return np.round(t * scale).astype(np.int64)


def load_participant(root: str | Path, participant: str, cfg: GalaxyPPGConfig | None = None) -> Session:
    """Load one participant's GalaxyWatch PPG (+ Polar ECG if present) into a Session."""
    cfg = cfg or GalaxyPPGConfig()
    base = Path(root) / "data" / participant
    if not base.exists():
        base = Path(root) / participant  # tolerate root pointing directly at participant folders

    ppg_path = _find_file(base / cfg.watch_dir, cfg.ppg_file_candidates)
    if ppg_path is None:
        raise FileNotFoundError(f"no PPG csv under {base / cfg.watch_dir} (candidates={cfg.ppg_file_candidates})")

    header, data = _read_csv(ppg_path)
    ti = _pick(header, cfg.ppg_time_col_candidates)
    vi = _pick(header, cfg.ppg_value_col_candidates)
    if ti < 0 or vi < 0:
        raise ValueError(
            f"could not locate PPG time/value columns in {ppg_path} (header={header}); "
            "set GalaxyPPGConfig column candidates to match."
        )
    t_mono = _to_mono_ns(data[:, ti].astype(np.float64), cfg.time_unit)
    green = np.round(data[:, vi].astype(np.float64)).astype(np.int32)
    streams = {"ppg": Stream("ppg", {"t_mono_ns": t_mono, "ppg_green": green})}

    ecg_path = _find_file(base / cfg.ecg_dir, cfg.ecg_file_candidates)
    if ecg_path is not None:
        eh, ed = _read_csv(ecg_path)
        eti, evi = _pick(eh, cfg.ecg_time_col_candidates), _pick(eh, cfg.ecg_value_col_candidates)
        if eti >= 0 and evi >= 0 and ed.size:
            streams["ecg"] = Stream(
                "ecg",
                {
                    "t_mono_ns": _to_mono_ns(ed[:, eti].astype(np.float64), cfg.time_unit),
                    "ecg_uv": ed[:, evi].astype(np.float32),
                },
            )

    anchor_mono = int(t_mono[0]) if t_mono.size else 0
    manifest = Manifest(
        session_id=f"galaxyppg-{participant}",
        device=DeviceInfo(
            model="SM-R9xx",
            model_name="Galaxy Watch 5 (GalaxyPPG dataset)",
            os="Wear OS",
            sdk=SdkInfo(name="samsung-health-sensor", version="dataset"),
            app_version="galaxyppg-loader",
        ),
        clock=ClockAnchor(source="dataset", anchor_mono_ns=anchor_mono, anchor_unix_ms=0, timezone="UTC"),
        session=SessionInfo(kind="adhoc", started_unix_ms=0, notes=f"GalaxyPPG participant {participant}"),
        streams=[StreamInfo(name=k, file=f"{k}.csv.gz", rows=len(v)) for k, v in streams.items()],
        provenance=Provenance(clinical=False, capture_app="galaxyppg"),
    )
    return Session(manifest=manifest, streams=streams)

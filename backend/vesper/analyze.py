"""Session-level orchestration: raw Session -> artifact rejection -> HRV + vascular + PTT ->
SessionReport, with quality and (non-clinical) provenance attached to the whole thing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from vesper import __version__
from vesper.contract import CONTRACT_VERSION, Session, Stream
from vesper.dsp.artifact import clean_ibi, reject_ppg_artifacts
from vesper.dsp.fiducials import detect_systolic_peaks
from vesper.hrv import frequency_domain, time_domain
from vesper.ptt import compute_ptt
from vesper.quality import summarize_quality
from vesper.vascular import compute_vascular
from vesper.vascular.result import VascularResult

_VASCULAR_METRICS = {
    "augmentation_index_pct": "aix",
    "reflection_index_pct": "ri",
    "stiffness_index_mps": "delta_t",
    "delta_t_ms": "delta_t",
    "sdppg_b_a": "sdppg",
    "sdppg_aging_index": "agi",
}


@dataclass
class SessionReport:
    session_id: str
    contract_version: str
    vesper_version: str
    clinical: bool  # always False
    device_model: str
    started_unix_ms: int
    hrv_time: dict[str, Any]
    hrv_freq: dict[str, Any]
    vascular: dict[str, Any]
    quality: dict[str, Any]
    provenance: dict[str, Any]
    ptt: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def ibi_from_ppg(ppg: Stream) -> np.ndarray:
    """Fallback IBI when no SDK IBI stream is present: systolic peak-to-peak intervals (ms)."""
    fs = ppg.estimate_fs()
    peaks, _ = detect_systolic_peaks(ppg["ppg_green"].astype(np.float64), fs)
    if peaks.size < 2:
        return np.array([])
    t = ppg["t_mono_ns"].astype(np.float64)
    return np.diff(t[peaks]) / 1e6


def _combine_vascular(results: list[VascularResult], height_m: float | None) -> VascularResult:
    nan = float("nan")
    if not results:
        return VascularResult("morphology", 0, 0, nan, nan, nan, nan, nan, nan, height_m, {}, "no clean segments")
    out: dict[str, float] = {}
    for metric, count_key in _VASCULAR_METRICS.items():
        vals, wts = [], []
        for r in results:
            v = getattr(r, metric)
            w = r.valid_counts.get(count_key, r.n_beats_used)
            if np.isfinite(v) and w > 0:
                vals.append(v)
                wts.append(w)
        out[metric] = float(np.average(vals, weights=wts)) if vals else nan
    valid_counts: dict[str, int] = {}
    for r in results:
        for k, v in r.valid_counts.items():
            valid_counts[k] = valid_counts.get(k, 0) + v
    return VascularResult(
        engine=results[0].engine,
        n_beats_total=sum(r.n_beats_total for r in results),
        n_beats_used=sum(r.n_beats_used for r in results),
        augmentation_index_pct=out["augmentation_index_pct"],
        reflection_index_pct=out["reflection_index_pct"],
        stiffness_index_mps=out["stiffness_index_mps"],
        delta_t_ms=out["delta_t_ms"],
        sdppg_b_a=out["sdppg_b_a"],
        sdppg_aging_index=out["sdppg_aging_index"],
        height_m=height_m,
        valid_counts=valid_counts,
        notes=f"pooled over {len(results)} clean segment(s)",
    )


def _vascular_over_segments(
    ppg: Stream, fs: float, segments: list[tuple[int, int]], engine: str, height_m: float | None
) -> VascularResult:
    green = ppg["ppg_green"].astype(np.float64)
    min_len = max(int(5 * fs), 1)
    usable = [(s, e) for (s, e) in segments if e - s >= min_len]
    if not usable:  # nothing survived; fall back to the whole signal so we still emit something
        usable = [(0, len(green))]
    results = []
    for s, e in usable:
        r = compute_vascular(green[s:e], fs, engine=engine, height_m=height_m)
        if r.n_beats_used > 0:
            results.append(r)
    return _combine_vascular(results, height_m)


def analyze_session(
    session: Session,
    height_m: float | None = None,
    vascular_engine: str = "morphology",
    ptt_distance_m: float | None = None,
) -> SessionReport:
    warnings: list[str] = []
    ppg = session.get("ppg")
    if ppg is None or len(ppg) == 0:
        raise ValueError("session has no PPG stream; cannot analyze")
    fs = ppg.estimate_fs()

    kept_mask, art_report = reject_ppg_artifacts(ppg, fs)
    if art_report.fraction_kept < 0.5:
        warnings.append(
            f"only {art_report.fraction_kept:.0%} of PPG survived artifact rejection — results are low-confidence"
        )

    vascular = _vascular_over_segments(ppg, fs, art_report.segments, vascular_engine, height_m)

    # HRV: prefer the SDK IBI stream; fall back to PPG peak-to-peak.
    if "ibi" in session:
        ibi_stream = session["ibi"]
        status = ibi_stream["status"] if "status" in ibi_stream else None
        nn, _, ibi_report = clean_ibi(ibi_stream["ibi_ms"].astype(np.float64), status=status)
        if ibi_report.fraction_kept < 0.7:
            warnings.append(f"IBI cleaning kept {ibi_report.fraction_kept:.0%} of intervals")
    else:
        warnings.append("no SDK IBI stream; deriving HRV from PPG peaks (less accurate)")
        nn, _, _ = clean_ibi(ibi_from_ppg(ppg))

    hrv_t = time_domain(nn)
    hrv_f = frequency_domain(nn)

    ptt_dict = None
    if "ecg" in session:
        ptt_res = compute_ptt(session["ecg"], ppg, distance_m=ptt_distance_m)
        ptt_dict = ptt_res.to_dict()

    quality = summarize_quality(ppg, art_report)
    m = session.manifest
    return SessionReport(
        session_id=m.session_id,
        contract_version=CONTRACT_VERSION,
        vesper_version=__version__,
        clinical=False,
        device_model=m.device.model,
        started_unix_ms=m.session.started_unix_ms,
        hrv_time=hrv_t.to_dict(),
        hrv_freq=hrv_f.to_dict(),
        vascular=vascular.to_dict(),
        quality=quality.to_dict(),
        provenance={
            "clinical": False,
            "capture_app": m.provenance.capture_app,
            "vascular_engine": vascular_engine,
            "sampling_rate_hz": fs,
            "non_clinical_reason": "wrist reflectance PPG; intra-individual trends only",
        },
        ptt=ptt_dict,
        warnings=warnings,
    )

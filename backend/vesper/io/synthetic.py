"""Synthetic PPG / IBI / ECG generator — lets the entire DSP pipeline run and be tested with no
hardware. The generator is parameterised so tests can assert *ground truth*:

  - ``augmentation`` controls the reflected-wave amplitude, so AIx / Reflection Index have a known
    direction (higher augmentation -> higher AIx/RI).
  - ``hr_bpm`` / ``rmssd_ms`` / ``resp_hz`` give the IBI series a known mean rate and variability.
  - ``ptt_ms`` time-aligns the optional ECG so Pulse Transit Time has a known value.

This is a *model*, not real physiology — it exists to exercise the math, not to validate it.
Real validation is against GalaxyPPG (vesper.io.galaxyppg) and, ultimately, the watch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vesper.contract import (
    ClockAnchor,
    DeviceInfo,
    Manifest,
    Provenance,
    SdkInfo,
    Session,
    SessionInfo,
    Status,
    Stream,
    StreamInfo,
    new_session_id,
)

_ANCHOR_MONO_NS = 1_000_000_000_000  # arbitrary, fixed monotonic origin for reproducibility
_ANCHOR_UNIX_MS = 1_749_500_000_000  # ~2025-06 wall-clock anchor


@dataclass
class SyntheticConfig:
    duration_s: float = 300.0
    fs_ppg: float = 25.0
    hr_bpm: float = 60.0
    rmssd_ms: float = 42.0          # target beat-to-beat variability
    resp_hz: float = 0.25           # respiratory (HF) modulation frequency
    rsa_ms: float = 20.0            # RSA amplitude (HF power) in ms
    lf_hz: float = 0.10             # low-frequency (LF) modulation frequency
    lf_ms: float = 18.0             # LF amplitude in ms
    # Pulse morphology (a 2-Gaussian forward+reflected model)
    augmentation: float = 0.35      # reflected-wave height relative to systolic; drives AIx/RI
    t_sys_s: float = 0.18           # systolic peak latency within a beat
    w_sys_s: float = 0.05
    t_dia_s: float = 0.42           # diastolic/reflected peak latency
    w_dia_s: float = 0.08
    adc_amplitude: float = 12000.0  # systolic pulse height in ADC counts
    adc_dc: float = 30000.0         # DC offset
    noise_frac: float = 0.015       # white-noise std as a fraction of pulse amplitude
    baseline_wander_frac: float = 0.05
    resp_amp_mod: float = 0.06      # respiration amplitude modulation of pulse height
    # Optional streams
    include_ibi: bool = True
    include_ecg: bool = False
    ptt_ms: float = 220.0           # ECG R-peak -> PPG foot delay
    fs_ecg: float = 500.0
    include_acc: bool = False
    # Artifact injection
    motion_bursts: int = 0
    motion_burst_s: float = 3.0
    seed: int = 0


# --------------------------------------------------------------------------- IBI


def synthesize_ibi_series(cfg: SyntheticConfig) -> tuple[np.ndarray, np.ndarray]:
    """Return (onset_times_s, interval_ms) where interval_ms[k] is the interval *starting* at
    onset_times_s[k]. len(onset_times_s) == len(interval_ms) + 1 (last onset closes the series)."""
    rng = np.random.default_rng(cfg.seed)
    mean_ibi = 60_000.0 / cfg.hr_bpm
    sigma_w = cfg.rmssd_ms / np.sqrt(2.0)  # white component -> successive-diff std ~= rmssd

    intervals: list[float] = []
    onsets: list[float] = [0.0]
    t = 0.0
    # Generate until total duration is covered.
    while t < cfg.duration_s:
        rsa = cfg.rsa_ms * np.sin(2 * np.pi * cfg.resp_hz * t)
        lf = cfg.lf_ms * np.sin(2 * np.pi * cfg.lf_hz * t + 0.7)
        ibi = mean_ibi + rsa + lf + rng.normal(0.0, sigma_w)
        ibi = float(np.clip(ibi, 300.0, 2000.0))  # physiological guard
        intervals.append(ibi)
        t += ibi / 1000.0
        onsets.append(t)
    return np.asarray(onsets), np.asarray(intervals)


# --------------------------------------------------------------------------- PPG


def _pulse(tau: np.ndarray, cfg: SyntheticConfig) -> np.ndarray:
    """Single-beat PPG morphology for elapsed-time array ``tau`` (s). Forward + reflected waves."""
    systolic = np.exp(-0.5 * ((tau - cfg.t_sys_s) / cfg.w_sys_s) ** 2)
    reflected = cfg.augmentation * np.exp(-0.5 * ((tau - cfg.t_dia_s) / cfg.w_dia_s) ** 2)
    return systolic + reflected


def _build_time_axis(cfg: SyntheticConfig, fs: float) -> tuple[np.ndarray, np.ndarray]:
    n = int(round(cfg.duration_s * fs))
    t_s = np.arange(n) / fs
    t_mono_ns = (_ANCHOR_MONO_NS + np.round(t_s * 1e9)).astype(np.int64)
    return t_s, t_mono_ns


def synthesize_ppg(
    cfg: SyntheticConfig, onsets_s: np.ndarray, intervals_ms: np.ndarray
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(cfg.seed + 1)
    t_s, t_mono_ns = _build_time_axis(cfg, cfg.fs_ppg)
    n = len(t_s)
    sig = np.full(n, cfg.adc_dc, dtype=np.float64)

    mean_ibi_s = float(np.mean(intervals_ms)) / 1000.0 if len(intervals_ms) else 1.0
    for k, start in enumerate(onsets_s):
        dur = (intervals_ms[k] / 1000.0) if k < len(intervals_ms) else mean_ibi_s
        idx = np.where((t_s >= start) & (t_s < start + dur))[0]
        if idx.size == 0:
            continue
        tau = t_s[idx] - start
        amp_mod = 1.0 + cfg.resp_amp_mod * np.sin(2 * np.pi * cfg.resp_hz * start)
        sig[idx] += cfg.adc_amplitude * amp_mod * _pulse(tau, cfg)

    # Baseline wander (slow) + white noise.
    sig += cfg.baseline_wander_frac * cfg.adc_amplitude * np.sin(2 * np.pi * 0.05 * t_s + 1.1)
    sig += cfg.baseline_wander_frac * 0.5 * cfg.adc_amplitude * np.sin(2 * np.pi * 0.013 * t_s)
    sig += rng.normal(0.0, cfg.noise_frac * cfg.adc_amplitude, size=n)

    quality = np.full(n, 0.95, dtype=np.float32)
    status = np.full(n, Status.GOOD.value, dtype="U16")

    # Motion artifacts: large low-freq excursions + spikes, flagged for host-side rejection.
    for _ in range(cfg.motion_bursts):
        if cfg.duration_s <= cfg.motion_burst_s:
            break
        b0 = rng.uniform(0, cfg.duration_s - cfg.motion_burst_s)
        bidx = np.where((t_s >= b0) & (t_s < b0 + cfg.motion_burst_s))[0]
        if bidx.size == 0:
            continue
        burst = 4.0 * cfg.adc_amplitude * np.sin(2 * np.pi * 1.5 * t_s[bidx])
        burst += rng.normal(0.0, cfg.adc_amplitude, size=bidx.size)
        sig[bidx] += burst
        quality[bidx] = 0.25
        status[bidx] = Status.MOTION.value

    green = np.clip(sig, 0, np.iinfo(np.int32).max).astype(np.int32)
    return {
        "t_mono_ns": t_mono_ns,
        "ppg_green": green,
        "quality": quality,
        "status": status,
    }


# --------------------------------------------------------------------------- ECG (for PTT)


def synthesize_ecg(cfg: SyntheticConfig, onsets_s: np.ndarray) -> dict[str, np.ndarray]:
    """ECG time-aligned to PPG: an R-peak precedes each PPG foot (beat onset) by ``ptt_ms``."""
    rng = np.random.default_rng(cfg.seed + 2)
    t_s, t_mono_ns = _build_time_axis(cfg, cfg.fs_ecg)
    n = len(t_s)
    ecg = rng.normal(0.0, 8.0, size=n)  # baseline noise (uV)
    # PTT is measured R-peak -> PPG systolic peak (the robust distal fiducial; see ptt.py). The
    # systolic peak sits ``t_sys_s`` after each beat onset, so the R-peak precedes it by ptt.
    r_times = onsets_s + cfg.t_sys_s - cfg.ptt_ms / 1000.0
    w = 0.010  # QRS width (s)
    for rt in r_times:
        if rt < 0 or rt > cfg.duration_s:
            continue
        idx = np.where((t_s >= rt - 0.05) & (t_s <= rt + 0.05))[0]
        if idx.size == 0:
            continue
        d = t_s[idx] - rt
        # R spike (up) with small Q and S deflections for a realistic-ish QRS.
        ecg[idx] += 1000.0 * np.exp(-0.5 * (d / w) ** 2)
        ecg[idx] -= 180.0 * np.exp(-0.5 * ((d + 0.025) / w) ** 2)
        ecg[idx] -= 220.0 * np.exp(-0.5 * ((d - 0.025) / w) ** 2)
    return {
        "t_mono_ns": t_mono_ns,
        "ecg_uv": ecg.astype(np.float32),
        "lead_off": np.zeros(n, dtype=np.int8),
    }


def synthesize_acc(cfg: SyntheticConfig) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(cfg.seed + 3)
    t_s, t_mono_ns = _build_time_axis(cfg, 25.0)
    n = len(t_s)
    base = np.zeros((n, 3), dtype=np.float64)
    base[:, 2] = 9.81  # gravity on z
    base += rng.normal(0.0, 0.02, size=(n, 3))
    return {
        "t_mono_ns": t_mono_ns,
        "acc_x": base[:, 0].astype(np.float32),
        "acc_y": base[:, 1].astype(np.float32),
        "acc_z": base[:, 2].astype(np.float32),
    }


# --------------------------------------------------------------------------- assembly


def synthesize_session(cfg: SyntheticConfig | None = None) -> Session:
    cfg = cfg or SyntheticConfig()
    onsets_s, intervals_ms = synthesize_ibi_series(cfg)

    streams: dict[str, Stream] = {}
    streams["ppg"] = Stream("ppg", synthesize_ppg(cfg, onsets_s, intervals_ms))

    if cfg.include_ibi and len(intervals_ms):
        ibi_t_mono = (_ANCHOR_MONO_NS + np.round(onsets_s[1:] * 1e9)).astype(np.int64)
        streams["ibi"] = Stream(
            "ibi",
            {
                "t_mono_ns": ibi_t_mono,
                "ibi_ms": intervals_ms.astype(np.float32),
                "status": np.full(len(intervals_ms), Status.GOOD.value, dtype="U16"),
            },
        )
    if cfg.include_ecg:
        streams["ecg"] = Stream("ecg", synthesize_ecg(cfg, onsets_s))
    if cfg.include_acc:
        streams["acc"] = Stream("acc", synthesize_acc(cfg))

    manifest = Manifest(
        session_id=new_session_id(),
        device=DeviceInfo(
            model="SYNTHETIC",
            model_name="synthetic-generator",
            os="n/a",
            sdk=SdkInfo(name="synthetic", version="0"),
            app_version="vesper-synthetic",
        ),
        clock=ClockAnchor(
            source="synthetic",
            anchor_mono_ns=_ANCHOR_MONO_NS,
            anchor_unix_ms=_ANCHOR_UNIX_MS,
            timezone="UTC",
        ),
        session=SessionInfo(
            kind="adhoc",
            started_unix_ms=_ANCHOR_UNIX_MS,
            ended_unix_ms=_ANCHOR_UNIX_MS + int(cfg.duration_s * 1000),
            notes=f"synthetic: hr={cfg.hr_bpm} rmssd={cfg.rmssd_ms} aug={cfg.augmentation}",
        ),
        streams=[StreamInfo(name=k, file=f"{k}.csv.gz", rows=len(v)) for k, v in streams.items()],
        provenance=Provenance(clinical=False, capture_app="vesper-synthetic"),
    )
    return Session(manifest=manifest, streams=streams)

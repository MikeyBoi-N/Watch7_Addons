"""Pulse Transit Time from synchronized ECG + PPG streams.

Requires both streams to share the monotonic clock (they do, per data-contract §2 — the companion
records one anchor for the session). PTT is matched per beat: for each ECG R-peak, the next PPG
**systolic peak** within a physiological window is paired with it.

We use the systolic peak (not the pulse foot) as the distal fiducial on purpose: the foot /
dicrotic-notch fiducials are frequently attenuated or absent on wrist reflectance PPG (notes
§5/§6), whereas the systolic peak is robust. This is "PTT-peak"; it runs longer than foot-based
PTT but is far more repeatable on this signal, which is what intra-individual trending needs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal

from vesper.contract import Stream
from vesper.dsp.fiducials import detect_systolic_peaks


@dataclass
class PTTResult:
    n_beats: int
    ptt_ms: float
    ptt_std_ms: float
    hr_bpm_ecg: float
    pwv_mps: float
    distance_m: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def detect_r_peaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    """R-peak detection: band-pass to the QRS band, then peak-pick with a refractory distance."""
    from vesper.dsp.filters import bandpass

    x = bandpass(ecg, fs, 5.0, min(20.0, 0.49 * fs))
    if x.size < int(fs):
        return np.array([], dtype=int)
    distance = max(1, int(0.3 * fs))  # <=200 bpm refractory
    prominence = float(1.5 * np.std(x))
    peaks, _ = signal.find_peaks(x, distance=distance, prominence=max(prominence, 1e-9))
    return peaks


def compute_ptt(
    ecg_stream: Stream,
    ppg_stream: Stream,
    distance_m: float | None = None,
    ptt_min_ms: float = 50.0,
    ptt_max_ms: float = 500.0,
) -> PTTResult:
    fs_ecg = ecg_stream.estimate_fs()
    fs_ppg = ppg_stream.estimate_fs()
    t_ecg = ecg_stream["t_mono_ns"].astype(np.float64)
    t_ppg = ppg_stream["t_mono_ns"].astype(np.float64)

    r_idx = detect_r_peaks(ecg_stream["ecg_uv"].astype(np.float64), fs_ecg)
    r_times = t_ecg[r_idx]

    peaks, _ = detect_systolic_peaks(ppg_stream["ppg_green"].astype(np.float64), fs_ppg)
    distal_times = np.sort(t_ppg[peaks]) if peaks.size else np.array([])

    nan = float("nan")
    if r_times.size < 2 or distal_times.size < 2:
        return PTTResult(0, nan, nan, nan, nan, distance_m)

    lo_ns, hi_ns = ptt_min_ms * 1e6, ptt_max_ms * 1e6
    ptts: list[float] = []
    j = 0
    for rt in r_times:
        # advance to the first systolic peak strictly after this R-peak
        while j < distal_times.size and distal_times[j] <= rt:
            j += 1
        k = j
        while k < distal_times.size and distal_times[k] - rt <= hi_ns:
            if distal_times[k] - rt >= lo_ns:
                ptts.append((distal_times[k] - rt) / 1e6)
                break
            k += 1

    if not ptts:
        return PTTResult(0, nan, nan, float(60.0 * fs_ecg / np.median(np.diff(r_idx))) if r_idx.size > 1 else nan, nan, distance_m)

    ptt_arr = np.asarray(ptts)
    ptt_ms = float(np.median(ptt_arr))
    rr_ms = np.diff(r_times) / 1e6
    hr = float(60_000.0 / np.median(rr_ms)) if rr_ms.size else nan
    pwv = distance_m / (ptt_ms / 1000.0) if (distance_m and ptt_ms > 0) else nan
    return PTTResult(
        n_beats=len(ptts),
        ptt_ms=ptt_ms,
        ptt_std_ms=float(np.std(ptt_arr)),
        hr_bpm_ecg=hr,
        pwv_mps=pwv,
        distance_m=distance_m,
    )

"""Frequency-domain HRV. The NN series is interpolated onto a uniform grid and a Welch PSD is
integrated over the standard VLF / LF / HF bands.

Bands (Hz): VLF 0.003–0.04, LF 0.04–0.15, HF 0.15–0.40 (Task Force 1996).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal

from vesper.dsp.filters import resample_uniform

VLF_BAND = (0.003, 0.04)
LF_BAND = (0.04, 0.15)
HF_BAND = (0.15, 0.40)


@dataclass
class HRVFreqResult:
    vlf_power: float
    lf_power: float
    hf_power: float
    total_power: float
    lf_hf_ratio: float
    lf_nu: float
    hf_nu: float
    lf_peak_hz: float
    hf_peak_hz: float
    fs_interp_hz: float

    def to_dict(self) -> dict:
        return asdict(self)


def _band_power(f: np.ndarray, pxx: np.ndarray, band: tuple[float, float]) -> float:
    m = (f >= band[0]) & (f < band[1])
    if not np.any(m):
        return 0.0
    return float(np.trapezoid(pxx[m], f[m]))


def _band_peak(f: np.ndarray, pxx: np.ndarray, band: tuple[float, float]) -> float:
    m = (f >= band[0]) & (f < band[1])
    if not np.any(m):
        return float("nan")
    sub_f, sub_p = f[m], pxx[m]
    return float(sub_f[int(np.argmax(sub_p))])


def frequency_domain(
    nn_ms: np.ndarray,
    t_beat_s: np.ndarray | None = None,
    fs_interp: float = 4.0,
) -> HRVFreqResult:
    nn = np.asarray(nn_ms, dtype=np.float64)
    nan = float("nan")
    if nn.size < 8:
        return HRVFreqResult(nan, nan, nan, nan, nan, nan, nan, nan, nan, fs_interp)

    if t_beat_s is None:
        t_beat_s = np.cumsum(nn) / 1000.0
    t_beat_s = np.asarray(t_beat_s, dtype=np.float64)

    t_u, x_u = resample_uniform(t_beat_s, nn, fs_interp)
    if x_u.size < 16:
        return HRVFreqResult(nan, nan, nan, nan, nan, nan, nan, nan, nan, fs_interp)
    x_u = x_u - np.mean(x_u)

    nperseg = min(len(x_u), 256)
    f, pxx = signal.welch(x_u, fs=fs_interp, nperseg=nperseg, detrend="linear")

    vlf = _band_power(f, pxx, VLF_BAND)
    lf = _band_power(f, pxx, LF_BAND)
    hf = _band_power(f, pxx, HF_BAND)
    total = vlf + lf + hf
    lf_hf = lf / hf if hf > 0 else nan
    denom = lf + hf
    return HRVFreqResult(
        vlf_power=vlf,
        lf_power=lf,
        hf_power=hf,
        total_power=total,
        lf_hf_ratio=lf_hf,
        lf_nu=float(100.0 * lf / denom) if denom > 0 else nan,
        hf_nu=float(100.0 * hf / denom) if denom > 0 else nan,
        lf_peak_hz=_band_peak(f, pxx, LF_BAND),
        hf_peak_hz=_band_peak(f, pxx, HF_BAND),
        fs_interp_hz=fs_interp,
    )

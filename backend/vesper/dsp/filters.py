"""Filtering and resampling primitives (scipy-backed)."""

from __future__ import annotations

import numpy as np
from scipy import signal


def _butter_sos(fs: float, low: float | None, high: float | None, order: int):
    nyq = 0.5 * fs
    if low and high:
        return signal.butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")
    if low:
        return signal.butter(order, low / nyq, btype="highpass", output="sos")
    if high:
        return signal.butter(order, high / nyq, btype="lowpass", output="sos")
    raise ValueError("specify at least one of low/high")


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass. Falls back gracefully on short signals."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 9:
        return x - np.mean(x)
    sos = _butter_sos(fs, low, min(high, 0.49 * fs), order)
    return signal.sosfiltfilt(sos, x)


def lowpass(x: np.ndarray, fs: float, high: float, order: int = 4) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 9:
        return x.copy()
    sos = _butter_sos(fs, None, min(high, 0.49 * fs), order)
    return signal.sosfiltfilt(sos, x)


def highpass(x: np.ndarray, fs: float, low: float, order: int = 4) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size < 9:
        return x - np.mean(x)
    sos = _butter_sos(fs, low, None, order)
    return signal.sosfiltfilt(sos, x)


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    sd = np.std(x)
    return (x - np.mean(x)) / sd if sd > 0 else x - np.mean(x)


def resample_uniform(
    t_s: np.ndarray, x: np.ndarray, fs_target: float
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly resample an irregular series onto a uniform grid (used for the HRV tachogram)."""
    t_s = np.asarray(t_s, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if t_s.size < 2:
        return t_s, x
    t_uniform = np.arange(t_s[0], t_s[-1], 1.0 / fs_target)
    x_uniform = np.interp(t_uniform, t_s, x)
    return t_uniform, x_uniform

"""PPG fiducial-point detection: beat segmentation, systolic/onset/dicrotic points, and the
second-derivative (SDPPG / "APG") a–e waves used by the vascular-morphology metrics.

Wrist reflectance PPG frequently *lacks* a clear dicrotic notch (docs/architecture.md). Detection
therefore fails gracefully: a beat whose notch/diastolic peak can't be found yields NaN for the
affected metric, and aggregation counts only the beats where detection succeeded. We never invent
a fiducial we can't see.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from vesper.dsp.filters import bandpass


def detect_systolic_peaks(
    ppg: np.ndarray, fs: float, min_hr: float = 40.0, max_hr: float = 200.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return (peak_indices, filtered_signal). Band-passes to the pulse band, then picks systolic
    peaks with a refractory distance derived from the max plausible heart rate."""
    filt = bandpass(ppg, fs, 0.5, 8.0)
    if filt.size < int(fs):
        return np.array([], dtype=int), filt
    distance = max(1, int(fs * 60.0 / max_hr))
    prominence = 0.3 * np.std(filt)
    peaks, _ = signal.find_peaks(filt, distance=distance, prominence=max(prominence, 1e-9))
    return peaks, filt


def detect_onsets(filt: np.ndarray, peaks: np.ndarray, fs: float) -> np.ndarray:
    """Pulse onset (foot) preceding each systolic peak = minimum in the upstroke window."""
    onsets = np.empty(len(peaks), dtype=int)
    max_rise = max(1, int(0.4 * fs))
    for i, p in enumerate(peaks):
        lo = max(0, p - max_rise)
        onsets[i] = lo + int(np.argmin(filt[lo : p + 1]))
    return onsets


@dataclass
class BeatFiducials:
    onset: int
    systolic: int
    end: int
    notch: int | None = None       # dicrotic notch
    diastolic: int | None = None   # reflected/diastolic peak
    # SDPPG a-e wave indices (within the beat window, relative to onset), if found.
    sdppg: dict[str, tuple[int, float]] | None = None


def segment_beats(filt: np.ndarray, peaks: np.ndarray, onsets: np.ndarray, fs: float) -> list[BeatFiducials]:
    """Build per-beat fiducial structures from detected peaks/onsets."""
    beats: list[BeatFiducials] = []
    for i in range(len(peaks) - 1):
        onset, peak, end = int(onsets[i]), int(peaks[i]), int(onsets[i + 1])
        if not (onset < peak < end):
            continue
        beats.append(beat_fiducials(filt, fs, onset, peak, end))
    return beats


def _find_notch_and_diastolic(seg: np.ndarray) -> tuple[int | None, int | None]:
    """On the down-slope of a single beat (seg starts at systolic peak), find the dicrotic notch
    (first local minimum) and the diastolic/reflected peak (first local maximum after it)."""
    if seg.size < 5:
        return None, None
    d = np.diff(seg)
    # notch: first index where slope turns from negative to positive (a local min)
    notch = None
    for k in range(1, len(d)):
        if d[k - 1] < 0 <= d[k]:
            notch = k
            break
    if notch is None:
        return None, None
    dia = None
    for k in range(notch + 1, len(d)):
        if d[k - 1] > 0 >= d[k]:
            dia = k
            break
    return notch, dia


def sdppg_waves(seg: np.ndarray, fs: float) -> dict[str, tuple[int, float]] | None:
    """Second-derivative PPG a–e waves. ``seg`` is one beat (onset..end). Returns the first five
    alternating extrema {a,b,c,d,e} of the smoothed second derivative, or None if fewer than five."""
    n = seg.size
    if n < 11:
        return None
    win = min(n if n % 2 else n - 1, max(5, int(0.06 * fs) | 1))
    poly = 3 if win > 3 else 2
    try:
        smooth = signal.savgol_filter(seg, win, poly)
    except ValueError:
        smooth = seg.astype(float)
    d2 = np.gradient(np.gradient(smooth))
    maxima, _ = signal.find_peaks(d2)
    minima, _ = signal.find_peaks(-d2)
    extrema = sorted([(int(i), "max") for i in maxima] + [(int(i), "min") for i in minima])
    # Walk to the first maximum (the 'a' wave), then take alternating extrema.
    seq: list[int] = []
    expect = "max"
    for idx, kind in extrema:
        if not seq:
            if kind == "max":
                seq.append(idx)
                expect = "min"
            continue
        if kind == expect:
            seq.append(idx)
            expect = "min" if expect == "max" else "max"
        if len(seq) == 5:
            break
    if len(seq) < 5:
        return None
    labels = ["a", "b", "c", "d", "e"]
    return {lab: (seq[i], float(d2[seq[i]])) for i, lab in enumerate(labels)}


def beat_fiducials(filt: np.ndarray, fs: float, onset: int, systolic: int, end: int) -> BeatFiducials:
    bf = BeatFiducials(onset=onset, systolic=systolic, end=end)
    # Dicrotic notch + diastolic peak on the down-slope (from systolic peak to beat end).
    notch_rel, dia_rel = _find_notch_and_diastolic(filt[systolic:end])
    if notch_rel is not None:
        bf.notch = systolic + notch_rel
    if dia_rel is not None:
        bf.diastolic = systolic + dia_rel
    bf.sdppg = sdppg_waves(filt[onset:end], fs)
    return bf

"""Host-side artifact rejection (data-contract §1: the host cleans, the watch never drops).

Consumes the SDK ``quality``/``status`` the watch carried, *plus* signal heuristics:
flat-line / sensor drop-out, clipping, and motion (excess window amplitude).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vesper.contract import Status, Stream


@dataclass
class ArtifactReport:
    n_total: int
    n_kept: int
    reasons: dict[str, int] = field(default_factory=dict)
    segments: list[tuple[int, int]] = field(default_factory=list)  # contiguous good [start, end)

    @property
    def fraction_kept(self) -> float:
        return self.n_kept / self.n_total if self.n_total else 0.0


_BAD_STATUS = {Status.MOTION.value, Status.OFF_WRIST.value, Status.UNKNOWN.value}


def _contiguous_segments(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    segs: list[tuple[int, int]] = []
    if mask.size == 0:
        return segs
    edges = np.diff(mask.astype(np.int8))
    starts = list(np.where(edges == 1)[0] + 1)
    ends = list(np.where(edges == -1)[0] + 1)
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(mask.size)
    for s, e in zip(starts, ends):
        if e - s >= min_len:
            segs.append((int(s), int(e)))
    return segs


def reject_ppg_artifacts(
    stream: Stream,
    fs: float | None = None,
    quality_thresh: float = 0.5,
    win_s: float = 2.0,
    motion_amp_ratio: float = 4.0,
    min_segment_s: float = 5.0,
    channel: str = "ppg_green",
) -> tuple[np.ndarray, ArtifactReport]:
    """Return (good_mask, report) for a PPG stream. ``good_mask`` is per-sample boolean."""
    x = stream[channel].astype(np.float64)
    n = x.size
    fs = fs or stream.estimate_fs()
    good = np.ones(n, dtype=bool)
    reasons: dict[str, int] = {}

    def _flag(bad: np.ndarray, reason: str) -> None:
        newly = bad & good
        if newly.any():
            reasons[reason] = reasons.get(reason, 0) + int(newly.sum())
            good[bad] = False

    if "quality" in stream:
        _flag(stream["quality"].astype(np.float64) < quality_thresh, "low_quality")
    if "status" in stream:
        st = stream["status"]
        bad_status = np.isin(st, list(_BAD_STATUS))
        _flag(bad_status, "bad_status")

    # Windowed heuristics (flat-line drop-out, motion-amplitude).
    w = max(1, int(win_s * fs)) if fs and not np.isnan(fs) else max(1, n // 50)
    if w >= 2 and n >= w:
        ptp = np.empty(n // w)
        std = np.empty(n // w)
        for i in range(n // w):
            seg = x[i * w : (i + 1) * w]
            ptp[i] = np.ptp(seg)
            std[i] = np.std(seg)
        med_ptp = np.median(ptp[ptp > 0]) if np.any(ptp > 0) else 0.0
        flat_thresh = 1e-6 * (np.std(x) + 1.0)
        for i in range(n // w):
            sl = slice(i * w, (i + 1) * w)
            if std[i] <= flat_thresh:
                _flag(_window_mask(n, sl), "flatline")
            elif med_ptp > 0 and ptp[i] > motion_amp_ratio * med_ptp:
                _flag(_window_mask(n, sl), "motion_amplitude")

    min_len = max(1, int(min_segment_s * fs)) if fs and not np.isnan(fs) else 1
    segments = _contiguous_segments(good, min_len)
    # Samples not inside an accepted segment are dropped from the kept count.
    kept_mask = np.zeros(n, dtype=bool)
    for s, e in segments:
        kept_mask[s:e] = True
    report = ArtifactReport(n_total=n, n_kept=int(kept_mask.sum()), reasons=reasons, segments=segments)
    return kept_mask, report


def _window_mask(n: int, sl: slice) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    m[sl] = True
    return m


def clean_ibi(
    ibi_ms: np.ndarray,
    status: np.ndarray | None = None,
    low: float = 300.0,
    high: float = 2000.0,
    ectopic_frac: float = 0.2,
    win: int = 5,
) -> tuple[np.ndarray, np.ndarray, ArtifactReport]:
    """Reject implausible / ectopic inter-beat intervals.

    Returns (kept_ibi, keep_mask, report). Ectopic detection compares each interval to the local
    rolling median; deviations beyond ``ectopic_frac`` are dropped (a standard NN-correction step).
    """
    ibi = np.asarray(ibi_ms, dtype=np.float64)
    n = ibi.size
    keep = np.ones(n, dtype=bool)
    reasons: dict[str, int] = {}

    def _flag(bad: np.ndarray, reason: str) -> None:
        newly = bad & keep
        if newly.any():
            reasons[reason] = reasons.get(reason, 0) + int(newly.sum())
            keep[bad] = False

    _flag((ibi < low) | (ibi > high), "out_of_range")
    if status is not None:
        _flag(np.asarray(status) != Status.GOOD.value, "bad_status")

    if n >= win:
        half = win // 2
        local_med = np.empty(n)
        for i in range(n):
            lo, hi = max(0, i - half), min(n, i + half + 1)
            local_med[i] = np.median(ibi[lo:hi])
        with np.errstate(divide="ignore", invalid="ignore"):
            dev = np.abs(ibi - local_med) / np.where(local_med > 0, local_med, np.nan)
        _flag(np.nan_to_num(dev, nan=1.0) > ectopic_frac, "ectopic")

    report = ArtifactReport(n_total=n, n_kept=int(keep.sum()), reasons=reasons)
    return ibi[keep], keep, report

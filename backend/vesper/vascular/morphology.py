"""In-house vascular morphology engine (numpy/scipy only — no pyPPG required).

Metric definitions (all from wrist reflectance PPG, so trend-only, non-clinical):

  - Reflection Index (RI)   = diastolic-peak height / systolic-peak height x 100%
                              (Millasseau 2002). Rises with reflected-wave amplitude.
  - Stiffness Index (SI)    = subject_height / dT  (m/s), dT = systolic->diastolic peak time.
                              Requires height; NaN without it.
  - delta_t (dT)            = time between systolic and diastolic peaks (ms).
  - Augmentation Index (AIx)= inflection-point height / systolic-peak height x 100%, using the
                              dicrotic notch as the inflection/shoulder.
  - SDPPG b/a and aging index (b-c-d-e)/a (Takazawa) from the second derivative — robust
                              stiffness/age surrogates that don't need the diastolic peak.

Every metric is computed per beat and aggregated with a NaN-aware median, so beats where a
fiducial can't be found (common at the wrist) simply don't contribute to that metric.
"""

from __future__ import annotations

import numpy as np

from vesper.dsp.fiducials import detect_onsets, detect_systolic_peaks, segment_beats
from vesper.vascular.result import VascularResult


def _nanmedian(values: list[float]) -> tuple[float, int]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), 0
    return float(np.median(arr)), int(arr.size)


def compute_morphology(ppg: np.ndarray, fs: float, height_m: float | None = None) -> VascularResult:
    peaks, filt = detect_systolic_peaks(ppg, fs)
    onsets = detect_onsets(filt, peaks, fs) if peaks.size else np.array([], dtype=int)
    beats = segment_beats(filt, peaks, onsets, fs) if peaks.size else []

    ri_list: list[float] = []
    aix_list: list[float] = []
    dt_list: list[float] = []
    ba_list: list[float] = []
    agi_list: list[float] = []

    for bf in beats:
        sys_amp = filt[bf.systolic] - filt[bf.onset]
        if sys_amp <= 0:
            continue
        if bf.diastolic is not None:
            dia_amp = filt[bf.diastolic] - filt[bf.onset]
            ri_list.append(dia_amp / sys_amp * 100.0)
            dt_list.append((bf.diastolic - bf.systolic) / fs * 1000.0)
        if bf.notch is not None:
            infl_amp = filt[bf.notch] - filt[bf.onset]
            aix_list.append(infl_amp / sys_amp * 100.0)
        if bf.sdppg is not None:
            a = bf.sdppg["a"][1]
            if a != 0:
                b, c, d, e = (bf.sdppg[k][1] for k in ("b", "c", "d", "e"))
                ba_list.append(b / a)
                agi_list.append((b - c - d - e) / a)

    ri, n_ri = _nanmedian(ri_list)
    aix, n_aix = _nanmedian(aix_list)
    dt_ms, n_dt = _nanmedian(dt_list)
    ba, n_ba = _nanmedian(ba_list)
    agi, n_agi = _nanmedian(agi_list)

    si = float("nan")
    if height_m is not None and np.isfinite(dt_ms) and dt_ms > 0:
        si = height_m / (dt_ms / 1000.0)

    n_used = sum(1 for bf in beats if filt[bf.systolic] - filt[bf.onset] > 0)
    notes = ""
    if beats and n_dt < 0.5 * len(beats):
        notes = (
            f"diastolic peak found in only {n_dt}/{len(beats)} beats — RI/SI/dT are low-confidence "
            "(expected for wrist reflectance PPG; trend, do not interpret absolutely)."
        )

    return VascularResult(
        engine="morphology",
        n_beats_total=len(beats),
        n_beats_used=n_used,
        augmentation_index_pct=aix,
        reflection_index_pct=ri,
        stiffness_index_mps=si,
        delta_t_ms=dt_ms,
        sdppg_b_a=ba,
        sdppg_aging_index=agi,
        height_m=height_m,
        valid_counts={"ri": n_ri, "aix": n_aix, "delta_t": n_dt, "sdppg": n_ba, "agi": n_agi},
        notes=notes,
    )

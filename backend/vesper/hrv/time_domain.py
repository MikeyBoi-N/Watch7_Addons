"""Time-domain HRV metrics. Inputs are cleaned NN (normal-to-normal) intervals in milliseconds.

Definitions follow Task Force (1996) / standard HRV conventions:
  - SDNN  : standard deviation of NN intervals.
  - RMSSD : root mean square of successive differences.
  - pNN50 : percentage of successive differences exceeding 50 ms.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class HRVTimeResult:
    n_intervals: int
    mean_nn_ms: float
    mean_hr_bpm: float
    sdnn_ms: float
    rmssd_ms: float
    sdsd_ms: float
    pnn50_pct: float
    pnn20_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


def time_domain(nn_ms: np.ndarray) -> HRVTimeResult:
    nn = np.asarray(nn_ms, dtype=np.float64)
    n = nn.size
    if n < 2:
        nan = float("nan")
        return HRVTimeResult(n, nan, nan, nan, nan, nan, nan, nan)
    mean_nn = float(np.mean(nn))
    diff = np.diff(nn)
    rmssd = float(np.sqrt(np.mean(diff**2)))
    sdnn = float(np.std(nn, ddof=1))
    sdsd = float(np.std(diff, ddof=1)) if diff.size >= 2 else float("nan")
    pnn50 = float(np.mean(np.abs(diff) > 50.0) * 100.0)
    pnn20 = float(np.mean(np.abs(diff) > 20.0) * 100.0)
    return HRVTimeResult(
        n_intervals=n,
        mean_nn_ms=mean_nn,
        mean_hr_bpm=float(60_000.0 / mean_nn),
        sdnn_ms=sdnn,
        rmssd_ms=rmssd,
        sdsd_ms=sdsd,
        pnn50_pct=pnn50,
        pnn20_pct=pnn20,
    )

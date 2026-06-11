"""Intra-individual baselines. The dashboard frames every metric as a delta from the subject's own
history (notes §5/§6), not against population/clinical norms — wrist reflectance PPG does not
support absolute thresholds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class Baseline:
    metric: str
    n: int
    mean: float
    std: float
    median: float
    mad: float          # median absolute deviation (robust scale)
    p25: float
    p75: float

    def to_dict(self) -> dict:
        return asdict(self)

    def z_score(self, value: float) -> float:
        """Standard z-score against the subject's own mean/std."""
        if not np.isfinite(value) or self.std == 0:
            return float("nan")
        return (value - self.mean) / self.std

    def robust_z(self, value: float) -> float:
        """Median/MAD z-score (0.6745 scaling), resistant to the odd bad night."""
        if not np.isfinite(value) or self.mad == 0:
            return float("nan")
        return 0.6745 * (value - self.median) / self.mad

    def delta(self, value: float) -> float:
        return value - self.median

    def classify(self, value: float, z_thresh: float = 2.0) -> str:
        z = self.robust_z(value)
        if not np.isfinite(z):
            return "unknown"
        if z > z_thresh:
            return "above_baseline"
        if z < -z_thresh:
            return "below_baseline"
        return "within_baseline"


def build_baseline(metric: str, values) -> Baseline:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        nan = float("nan")
        return Baseline(metric, 0, nan, nan, nan, nan, nan, nan)
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    return Baseline(
        metric=metric,
        n=int(arr.size),
        mean=float(np.mean(arr)),
        std=float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        median=median,
        mad=mad,
        p25=float(np.percentile(arr, 25)),
        p75=float(np.percentile(arr, 75)),
    )

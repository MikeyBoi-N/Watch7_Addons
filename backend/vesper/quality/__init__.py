"""Quality + provenance carried through to every computed metric.

Wrist reflectance PPG is non-clinical; that fact, plus how much of a session survived artifact
rejection and the SDK's own quality opinion, rides alongside every number the backend emits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from vesper.contract import Stream
from vesper.dsp.artifact import ArtifactReport


@dataclass
class QualitySummary:
    n_samples: int
    fraction_kept: float
    mean_sdk_quality: float
    reasons: dict[str, int]

    def to_dict(self) -> dict:
        return asdict(self)


def summarize_quality(stream: Stream, report: ArtifactReport) -> QualitySummary:
    if "quality" in stream and len(stream):
        mean_q = float(np.mean(stream["quality"].astype(np.float64)))
    else:
        mean_q = float("nan")
    return QualitySummary(
        n_samples=report.n_total,
        fraction_kept=report.fraction_kept,
        mean_sdk_quality=mean_q,
        reasons=dict(report.reasons),
    )

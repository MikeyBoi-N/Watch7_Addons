"""Signal processing: filtering, fiducial detection, and host-side artifact rejection.

All artifact rejection lives here on the *host* — the watch never drops samples (data-contract
§1). Functions here consume the SDK quality/status the watch carried plus their own heuristics.
"""

from vesper.dsp.filters import bandpass, lowpass, highpass, resample_uniform, zscore
from vesper.dsp.fiducials import (
    BeatFiducials,
    detect_systolic_peaks,
    detect_onsets,
    segment_beats,
    beat_fiducials,
)
from vesper.dsp.artifact import (
    ArtifactReport,
    reject_ppg_artifacts,
    clean_ibi,
)

__all__ = [
    "bandpass",
    "lowpass",
    "highpass",
    "resample_uniform",
    "zscore",
    "BeatFiducials",
    "detect_systolic_peaks",
    "detect_onsets",
    "segment_beats",
    "beat_fiducials",
    "ArtifactReport",
    "reject_ppg_artifacts",
    "clean_ibi",
]

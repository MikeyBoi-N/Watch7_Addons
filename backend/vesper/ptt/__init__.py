"""Pulse Transit Time / Pulse Wave Velocity spot tool.

PTT = time from the ECG R-peak to the foot of the following PPG pulse. PWV = distance / PTT, a
proxy for arterial stiffness. ECG on the Watch 7 is **on-demand only**, so this is a spot
measurement, never an overnight metric (notes §4.4).
"""

from vesper.ptt.ptt import PTTResult, compute_ptt, detect_r_peaks

__all__ = ["PTTResult", "compute_ptt", "detect_r_peaks"]

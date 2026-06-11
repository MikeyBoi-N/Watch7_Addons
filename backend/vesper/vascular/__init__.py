"""Vascular Load analog (AIx / Stiffness Index / Reflection Index).

Two interchangeable engines behind one `VascularResult` (adapter pattern):
  - "morphology" : in-house numpy/scipy engine. The tested default; no extra deps.
  - "pyppg"      : optional pyPPG engine (pip install 'vesper[pyppg]'), richer but UNVERIFIED on
                   wrist data — see pyppg_adapter.py.
"""

from __future__ import annotations

import numpy as np

from vesper.vascular.morphology import compute_morphology
from vesper.vascular.result import VascularResult

__all__ = ["VascularResult", "compute_vascular", "compute_morphology", "available_engines"]


def available_engines() -> list[str]:
    engines = ["morphology"]
    from vesper.vascular.pyppg_adapter import pyppg_available

    if pyppg_available():
        engines.append("pyppg")
    return engines


def compute_vascular(
    ppg: np.ndarray, fs: float, engine: str = "morphology", height_m: float | None = None
) -> VascularResult:
    if engine == "morphology":
        return compute_morphology(ppg, fs, height_m=height_m)
    if engine == "pyppg":
        from vesper.vascular.pyppg_adapter import compute_pyppg

        return compute_pyppg(ppg, fs, height_m=height_m)
    raise ValueError(f"unknown vascular engine {engine!r}; available: {available_engines()}")

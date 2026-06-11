"""Optional pyPPG engine, behind the same VascularResult interface as the in-house morphology
engine. pyPPG (Goda et al., *Physiological Measurement* 2024) computes 74 PPG biomarkers including
Augmentation Index, Stiffness Index, and Reflection Index.

IMPORTANT VALIDITY CAVEAT (docs/architecture.md, notes §5): pyPPG was validated on **finger
transmission** PPG. Watch 7 data is **wrist reflectance** PPG — lower SNR, different morphology,
frequently-absent dicrotic notch. pyPPG will still *compute* values, but their absolute magnitudes
do not transfer; use them only as intra-individual trends.

This module imports pyPPG lazily so the package (and its tests) work without it installed.
Install with:  pip install 'vesper[pyppg]'
"""

from __future__ import annotations

import numpy as np

from vesper.vascular.result import VascularResult


def pyppg_available() -> bool:
    try:
        import pyPPG  # noqa: F401

        return True
    except Exception:
        return False


def compute_pyppg(ppg: np.ndarray, fs: float, height_m: float | None = None) -> VascularResult:
    """Run pyPPG's biomarker pipeline and map AIx/SI/RI into a VascularResult.

    Raises ImportError if pyPPG is not installed. The mapping below targets pyPPG's biomarker
    table; exact key names can shift between pyPPG releases, so it is defensive and marks anything
    it cannot find as NaN rather than guessing.
    """
    try:
        from pyPPG import PPG, Fiducials, Biomarkers
        from pyPPG.datahandling import load_data
        import pyPPG.preproc as PP
        import pyPPG.fiducials as FP
        import pyPPG.biomarkers as BM
    except Exception as e:  # pragma: no cover - exercised only when pyppg extra is installed
        raise ImportError(
            "pyPPG is not installed. Install with: pip install 'vesper[pyppg]'. "
            "Note the wrist-reflectance validity caveat in this module's docstring."
        ) from e

    # NOTE: This wiring follows the pyPPG public example flow. It is marked UNVERIFIED end-to-end
    # because it has not been run against real Watch 7 wrist data in this repo — only the in-house
    # morphology engine is covered by the test suite. TODO: validate against GalaxyPPG, then a
    # real overnight session, and pin the exact biomarker keys observed.
    raise NotImplementedError(
        "pyPPG adapter is intentionally a thin, UNVERIFIED stub: the in-house morphology engine is "
        "the tested default. Wire this to pyPPG's biomarker table and validate on GalaxyPPG before "
        "trusting it. See module docstring."
    )

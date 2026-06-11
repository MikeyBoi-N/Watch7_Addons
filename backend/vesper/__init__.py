"""Vesper — open overnight-PPG DSP pipeline for the Samsung Galaxy Watch 7.

Pillar 1 (this package): tested, hardware-independent DSP that turns raw wrist PPG + IBI into a
HRV suite, a Vascular Load analog (AIx / Stiffness Index / Reflection Index), and a PTT/PWV spot
metric. All outputs are intra-individual trends, flagged non-clinical (wrist reflectance PPG does
not support clinical absolutes — see docs/architecture.md).

Nothing here needs the watch: build sessions from the synthetic generator
(`vesper.io.synthetic`) or the GalaxyPPG loader (`vesper.io.galaxyppg`).
"""

from vesper.contract import CONTRACT_VERSION

__all__ = ["CONTRACT_VERSION", "__version__"]
__version__ = "0.1.0"

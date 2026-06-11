"""IO adapters: turn external sources into `vesper.contract.Session` objects, and back.

Sources (all produce a Session with the same shape, per the adapter pattern):
  - archive.py    : the canonical on-disk session archive (vesper-session-<id>.zip)
  - synthetic.py  : physiologically-plausible synthetic PPG/IBI/ECG (no hardware needed)
  - galaxyppg.py  : the GalaxyPPG public dataset (wrist PPG + reference ECG)
  - capability.py : Milestone 0 capability reports
"""

from vesper.io.archive import read_archive, write_archive
from vesper.io.synthetic import SyntheticConfig, synthesize_session, synthesize_ibi_series

__all__ = [
    "read_archive",
    "write_archive",
    "SyntheticConfig",
    "synthesize_session",
    "synthesize_ibi_series",
]

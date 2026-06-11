"""Result type shared by every vascular engine (in-house morphology, pyPPG, ...)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class VascularResult:
    """The Vascular Load analog: Augmentation Index, Stiffness Index, Reflection Index, plus
    supporting second-derivative (SDPPG) ratios. All values are intra-individual trend inputs,
    NOT clinical absolutes (docs/architecture.md, §5 of the data contract)."""

    engine: str
    n_beats_total: int
    n_beats_used: int
    augmentation_index_pct: float
    reflection_index_pct: float
    stiffness_index_mps: float
    delta_t_ms: float
    sdppg_b_a: float
    sdppg_aging_index: float
    height_m: float | None = None
    valid_counts: dict[str, int] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

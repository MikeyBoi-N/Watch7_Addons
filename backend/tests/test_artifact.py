import numpy as np

from vesper.dsp.artifact import clean_ibi, reject_ppg_artifacts
from vesper.io.synthetic import SyntheticConfig, synthesize_session


def test_motion_burst_is_flagged():
    cfg = SyntheticConfig(duration_s=60.0, fs_ppg=25.0, motion_bursts=2, motion_burst_s=4.0, seed=3)
    session = synthesize_session(cfg)
    mask, report = reject_ppg_artifacts(session["ppg"], fs=25.0)
    # Some samples must be rejected, but not the whole night.
    assert 0.0 < report.fraction_kept < 1.0
    # The status/quality path should attribute rejections.
    assert sum(report.reasons.values()) > 0
    # The good mask should align with the kept count.
    assert mask.sum() == report.n_kept


def test_clean_session_keeps_almost_everything():
    session = synthesize_session(SyntheticConfig(duration_s=60.0, motion_bursts=0))
    _, report = reject_ppg_artifacts(session["ppg"], fs=25.0)
    assert report.fraction_kept > 0.9


def test_clean_ibi_rejects_implausible_and_ectopic():
    ibi = np.array([800, 810, 200, 805, 2200, 815, 808], dtype=float)  # 200 too low, 2200 too high
    kept, mask, report = clean_ibi(ibi)
    assert report.n_total == 7
    assert 200 not in kept and 2200 not in kept
    assert report.reasons.get("out_of_range", 0) >= 2
    assert kept.size == mask.sum()


def test_clean_ibi_all_good():
    ibi = np.array([800, 805, 802, 808, 798, 803], dtype=float)
    kept, _, report = clean_ibi(ibi)
    assert report.n_kept == 6
    assert kept.size == 6

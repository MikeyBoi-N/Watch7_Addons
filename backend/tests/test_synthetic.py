import numpy as np

from vesper.contract import STREAM_SCHEMAS
from vesper.io.synthetic import SyntheticConfig, synthesize_ibi_series, synthesize_session


def test_ibi_series_mean_tracks_hr():
    cfg = SyntheticConfig(duration_s=200, hr_bpm=60)
    onsets, intervals = synthesize_ibi_series(cfg)
    assert onsets.size == intervals.size + 1
    assert abs(np.mean(intervals) - 1000.0) < 40.0  # 60 bpm -> ~1000 ms
    assert np.all((intervals >= 300) & (intervals <= 2000))


def test_session_streams_have_contract_columns():
    cfg = SyntheticConfig(duration_s=20, include_ecg=True, include_acc=True)
    session = synthesize_session(cfg)
    for name, stream in session.streams.items():
        required = [c.name for c in STREAM_SCHEMAS[name] if c.required]
        for col in required:
            assert col in stream.columns, f"{name} missing required column {col}"
        # uniform lengths
        lengths = {len(v) for v in stream.columns.values()}
        assert len(lengths) == 1


def test_ppg_sampling_rate_matches_config():
    cfg = SyntheticConfig(duration_s=30, fs_ppg=25.0)
    session = synthesize_session(cfg)
    assert abs(session["ppg"].estimate_fs() - 25.0) < 0.5


def test_higher_hr_more_beats():
    slow = synthesize_session(SyntheticConfig(duration_s=60, hr_bpm=50))
    fast = synthesize_session(SyntheticConfig(duration_s=60, hr_bpm=90))
    assert len(fast["ibi"]) > len(slow["ibi"])

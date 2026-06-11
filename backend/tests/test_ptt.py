import numpy as np

from vesper.io.synthetic import SyntheticConfig, synthesize_session
from vesper.ptt import compute_ptt, detect_r_peaks


def test_recovers_configured_ptt():
    cfg = SyntheticConfig(duration_s=40.0, fs_ppg=100.0, fs_ecg=500.0, hr_bpm=60, ptt_ms=220.0, include_ecg=True)
    session = synthesize_session(cfg)
    res = compute_ptt(session["ecg"], session["ppg"])
    assert res.n_beats > 20
    assert abs(res.ptt_ms - 220.0) < 35.0  # foot-detection resolution + filtering slack
    assert 50 < res.hr_bpm_ecg < 70


def test_pwv_from_distance():
    cfg = SyntheticConfig(duration_s=30.0, fs_ppg=100.0, hr_bpm=60, ptt_ms=200.0, include_ecg=True)
    session = synthesize_session(cfg)
    res = compute_ptt(session["ecg"], session["ppg"], distance_m=0.5)
    assert np.isfinite(res.pwv_mps)
    assert res.pwv_mps == 0.5 / (res.ptt_ms / 1000.0)


def test_r_peak_count_matches_heart_rate():
    cfg = SyntheticConfig(duration_s=20.0, fs_ecg=500.0, hr_bpm=60, include_ecg=True)
    session = synthesize_session(cfg)
    peaks = detect_r_peaks(session["ecg"]["ecg_uv"].astype(float), 500.0)
    # ~60 bpm over 20 s -> ~20 beats, allow detection slack at the edges.
    assert 16 <= peaks.size <= 22

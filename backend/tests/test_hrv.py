import numpy as np

from vesper.hrv import frequency_domain, time_domain
from vesper.io.synthetic import SyntheticConfig, synthesize_ibi_series


def test_time_domain_exact():
    # Hand-built NN series with known successive differences.
    nn = np.array([800, 820, 810, 840, 800], dtype=float)
    r = time_domain(nn)
    diffs = np.diff(nn)  # [20, -10, 30, -40]
    assert r.n_intervals == 5
    assert r.rmssd_ms == np.sqrt(np.mean(diffs**2))
    assert r.sdnn_ms == np.std(nn, ddof=1)
    assert r.mean_nn_ms == 814.0  # (800+820+810+840+800)/5
    assert r.mean_hr_bpm == 60_000.0 / 814.0
    # |diffs| = [20, 10, 30, 40]; 2 of 4 are strictly > 20 ms -> pNN20 = 50%
    assert r.pnn20_pct == 50.0
    # 0 of 4 exceed 50 ms
    assert r.pnn50_pct == 0.0


def test_time_domain_handles_short_input():
    r = time_domain(np.array([800.0]))
    assert r.n_intervals == 1
    assert np.isnan(r.rmssd_ms)


def test_freq_domain_directional():
    # HF-dominant (strong respiratory modulation at 0.25 Hz, weak LF).
    hf_cfg = SyntheticConfig(duration_s=400, rmssd_ms=10, rsa_ms=55, resp_hz=0.25, lf_ms=5, lf_hz=0.10)
    _, hf_int = synthesize_ibi_series(hf_cfg)
    # LF-dominant (strong 0.10 Hz, weak respiratory).
    lf_cfg = SyntheticConfig(duration_s=400, rmssd_ms=10, rsa_ms=5, resp_hz=0.25, lf_ms=55, lf_hz=0.10)
    _, lf_int = synthesize_ibi_series(lf_cfg)

    hf_res = frequency_domain(hf_int)
    lf_res = frequency_domain(lf_int)

    assert np.isfinite(hf_res.lf_hf_ratio) and np.isfinite(lf_res.lf_hf_ratio)
    # The LF-dominant series must have a larger LF/HF ratio than the HF-dominant one.
    assert lf_res.lf_hf_ratio > hf_res.lf_hf_ratio
    # Spectral peaks land in the expected bands.
    assert 0.20 < hf_res.hf_peak_hz < 0.30
    assert 0.05 < lf_res.lf_peak_hz < 0.15

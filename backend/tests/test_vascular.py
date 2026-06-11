import numpy as np
import pytest

from vesper.io.synthetic import SyntheticConfig, synthesize_session
from vesper.vascular import available_engines, compute_vascular


def _ppg(aug, fs=64.0, dur=60.0):
    cfg = SyntheticConfig(duration_s=dur, fs_ppg=fs, augmentation=aug, noise_frac=0.01, hr_bpm=60)
    s = synthesize_session(cfg)
    return s["ppg"]["ppg_green"].astype(float), fs


def test_reflection_index_increases_with_augmentation():
    low, fs = _ppg(0.20)
    high, _ = _ppg(0.55)
    r_low = compute_vascular(low, fs, height_m=1.75)
    r_high = compute_vascular(high, fs, height_m=1.75)

    assert r_low.n_beats_used > 20 and r_high.n_beats_used > 20
    assert np.isfinite(r_low.reflection_index_pct) and np.isfinite(r_high.reflection_index_pct)
    # The whole point of the augmentation knob: more reflected wave -> higher RI.
    assert r_high.reflection_index_pct > r_low.reflection_index_pct + 10


def test_stiffness_index_tracks_delta_t():
    ppg, fs = _ppg(0.45)
    res = compute_vascular(ppg, fs, height_m=1.75)
    # Synthetic systolic->diastolic spacing is 0.42 - 0.18 = 0.24 s.
    assert 180 < res.delta_t_ms < 300
    # SI = height / dT.
    assert res.stiffness_index_mps == pytest.approx(1.75 / (res.delta_t_ms / 1000.0), rel=1e-6)
    assert 5.0 < res.stiffness_index_mps < 10.0


def test_no_height_means_nan_stiffness():
    ppg, fs = _ppg(0.45)
    res = compute_vascular(ppg, fs, height_m=None)
    assert np.isnan(res.stiffness_index_mps)
    assert np.isfinite(res.reflection_index_pct)


def test_works_at_watch_sampling_rate():
    # Real Watch 7 PPG_CONTINUOUS is ~25 Hz; we should still return finite RI there.
    ppg, fs = _ppg(0.5, fs=25.0)
    res = compute_vascular(ppg, fs, height_m=1.75)
    assert res.n_beats_used > 10
    assert np.isfinite(res.reflection_index_pct)


def test_engine_registry_and_unknown():
    assert "morphology" in available_engines()
    with pytest.raises(ValueError, match="unknown vascular engine"):
        compute_vascular(np.zeros(100), 25.0, engine="nope")

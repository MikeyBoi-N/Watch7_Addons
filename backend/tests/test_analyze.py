import math

from vesper.analyze import analyze_session
from vesper.io.synthetic import SyntheticConfig, synthesize_session


def test_end_to_end_report():
    cfg = SyntheticConfig(duration_s=120.0, fs_ppg=50.0, hr_bpm=60, rmssd_ms=42, augmentation=0.45, include_ecg=True)
    session = synthesize_session(cfg)
    report = analyze_session(session, height_m=1.75, ptt_distance_m=0.5)

    # Non-clinical flag rides through everywhere.
    assert report.clinical is False
    assert report.provenance["clinical"] is False
    assert "trend" in report.provenance["non_clinical_reason"].lower()

    # HRV sane.
    assert 50 < report.hrv_time["mean_hr_bpm"] < 70
    assert report.hrv_time["rmssd_ms"] > 0
    assert math.isfinite(report.hrv_freq["lf_hf_ratio"])

    # Vascular sane.
    assert math.isfinite(report.vascular["reflection_index_pct"])
    assert math.isfinite(report.vascular["stiffness_index_mps"])
    assert report.vascular["n_beats_used"] > 30

    # PTT present because ECG was included.
    assert report.ptt is not None
    assert report.ptt["n_beats"] > 0

    # Serializable.
    d = report.to_dict()
    assert d["contract_version"] == "1.0.0"


def test_analyze_without_ecg_has_no_ptt():
    session = synthesize_session(SyntheticConfig(duration_s=60.0, include_ecg=False))
    report = analyze_session(session, height_m=1.7)
    assert report.ptt is None


def test_analyze_raises_without_ppg():
    session = synthesize_session(SyntheticConfig(duration_s=10.0))
    del session.streams["ppg"]
    try:
        analyze_session(session)
        assert False, "expected ValueError"
    except ValueError:
        pass

import json

import pytest

from vesper.io.capability import load_capability_report, parse_capability_report

SAMPLE = {
    "contract_version": "1.0.0",
    "generated_unix_ms": 1749500000000,
    "device": {"model": "SM-L310", "model_name": "Galaxy Watch 7", "os": "Wear OS 5"},
    "trackers": [
        {"type": "PPG_CONTINUOUS", "available": True, "sample_rates_hz": [25], "value_keys": ["PPG_GREEN", "PPG_RED", "PPG_IR"]},
        {"type": "HEART_RATE", "available": True, "value_keys": ["HEART_RATE", "IBI"]},
        {"type": "ECG", "available": False, "reason": "not reported by HealthTrackingService"},
    ],
}


def test_parse_and_query():
    r = parse_capability_report(SAMPLE)
    assert r.is_available("PPG_CONTINUOUS")
    assert not r.is_available("ECG")
    assert r.get("PPG_CONTINUOUS").value_keys == ["PPG_GREEN", "PPG_RED", "PPG_IR"]
    assert set(r.available_types()) == {"PPG_CONTINUOUS", "HEART_RATE"}
    assert "Galaxy Watch 7" in r.summary()


def test_rejects_incompatible_version():
    bad = dict(SAMPLE, contract_version="2.0.0")
    with pytest.raises(ValueError):
        parse_capability_report(bad)


def test_load_from_file(tmp_path):
    p = tmp_path / "cap.json"
    p.write_text(json.dumps(SAMPLE), encoding="utf-8")
    r = load_capability_report(p)
    assert r.is_available("PPG_CONTINUOUS")

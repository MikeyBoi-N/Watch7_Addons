import numpy as np

from vesper.baselines import build_baseline


def test_baseline_stats_and_classification():
    rng = np.random.default_rng(0)
    values = rng.normal(50.0, 5.0, size=200)
    b = build_baseline("rmssd_ms", values)
    assert b.n == 200
    assert abs(b.mean - 50.0) < 1.0
    assert abs(b.median - 50.0) < 1.5

    # A value far above the subject's own spread classifies as above_baseline.
    assert b.classify(80.0) == "above_baseline"
    assert b.classify(20.0) == "below_baseline"
    assert b.classify(50.0) == "within_baseline"
    assert b.z_score(b.mean) == 0.0


def test_baseline_empty_is_safe():
    b = build_baseline("x", [np.nan, np.nan])
    assert b.n == 0
    assert b.classify(5.0) == "unknown"

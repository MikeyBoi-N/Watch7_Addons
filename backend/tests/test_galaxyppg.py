"""Exercise the GalaxyPPG loader against a tiny fixture matching the documented layout.

The real dataset is not vendored; this proves the parsing path works and the column-candidate
resolution behaves, so the loader is ready when the data is dropped in.
"""

import numpy as np

from vesper.io.galaxyppg import GalaxyPPGConfig, load_participant


def _make_fixture(root):
    watch = root / "data" / "P01" / "GalaxyWatch"
    ecg = root / "data" / "P01" / "PolarH10"
    watch.mkdir(parents=True)
    ecg.mkdir(parents=True)
    # 5 Hz-ish dummy timestamps in ms.
    lines = ["timestamp,ppg"]
    for i in range(50):
        lines.append(f"{1000 + i * 40},{12000 + (i % 7) * 100}")
    (watch / "PPG.csv").write_text("\n".join(lines), encoding="utf-8")

    elines = ["timestamp,ecg"]
    for i in range(100):
        elines.append(f"{1000 + i * 2},{i % 10}")
    (ecg / "ECG.csv").write_text("\n".join(elines), encoding="utf-8")


def test_load_participant(tmp_path):
    _make_fixture(tmp_path)
    session = load_participant(tmp_path, "P01", GalaxyPPGConfig(time_unit="ms"))
    assert "ppg" in session
    assert "ecg" in session
    assert len(session["ppg"]) == 50
    assert session["ppg"]["t_mono_ns"].dtype == np.int64
    # 40 ms spacing -> 25 Hz
    assert abs(session["ppg"].estimate_fs() - 25.0) < 1.0
    assert session.manifest.device.model_name.startswith("Galaxy Watch 5")

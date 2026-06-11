import json

from vesper.cli.__main__ import main


def test_synth_then_analyze(tmp_path, capsys):
    archive = tmp_path / "s.zip"
    rc = main(["synth", "--out", str(archive), "--minutes", "1", "--ecg", "--augmentation", "0.5"])
    assert rc == 0
    assert archive.exists()

    report = tmp_path / "report.json"
    rc = main(["analyze", str(archive), "--height-m", "1.75", "--out", str(report)])
    assert rc == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["clinical"] is False
    assert data["hrv_time"]["mean_hr_bpm"] > 0
    assert data["ptt"] is not None


def test_validate(tmp_path):
    archive = tmp_path / "s.zip"
    main(["synth", "--out", str(archive), "--minutes", "1"])
    rc = main(["validate", str(archive)])
    assert rc == 0

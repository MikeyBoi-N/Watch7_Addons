import gzip
import io
import json
import zipfile

import numpy as np
import pytest

from vesper.io.archive import read_archive, write_archive
from vesper.io.synthetic import SyntheticConfig, synthesize_session


def test_archive_roundtrip(tmp_path):
    session = synthesize_session(SyntheticConfig(duration_s=20.0, include_ecg=True, include_acc=True))
    path = tmp_path / "s.zip"
    write_archive(path, session.manifest, session.streams)

    loaded = read_archive(path)
    assert set(loaded.streams) == set(session.streams)
    # PPG values survive the CSV round-trip exactly (int channel).
    np.testing.assert_array_equal(
        loaded["ppg"]["ppg_green"], session["ppg"]["ppg_green"]
    )
    np.testing.assert_array_equal(loaded["ppg"]["t_mono_ns"], session["ppg"]["t_mono_ns"])
    # Every stream entry got a hash + row count.
    for s in loaded.manifest.streams:
        assert len(s.sha256) == 64
        assert s.rows == len(loaded[s.name])


def test_archive_detects_corruption(tmp_path):
    session = synthesize_session(SyntheticConfig(duration_s=10.0))
    path = tmp_path / "s.zip"
    write_archive(path, session.manifest, session.streams)

    # Rewrite the ppg payload with tampered bytes but keep the manifest's old hash.
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        contents = {n: zf.read(n) for n in names}
    csv_bytes = gzip.decompress(contents["ppg.csv.gz"])
    tampered = csv_bytes.replace(b"\n", b"\n", 1) + b"999999,1,2\n"  # add a junk row
    contents["ppg.csv.gz"] = gzip.compress(tampered)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n, b in contents.items():
            zf.writestr(n, b)
    path.write_bytes(buf.getvalue())

    with pytest.raises(ValueError, match="integrity check failed"):
        read_archive(path)


def test_archive_rejects_incompatible_version(tmp_path):
    session = synthesize_session(SyntheticConfig(duration_s=5.0))
    path = tmp_path / "s.zip"
    write_archive(path, session.manifest, session.streams)
    # Bump the on-disk manifest to a future major version.
    with zipfile.ZipFile(path, "r") as zf:
        contents = {n: zf.read(n) for n in zf.namelist()}
    man = json.loads(contents["manifest.json"])
    man["contract_version"] = "2.0.0"
    contents["manifest.json"] = json.dumps(man).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n, b in contents.items():
            zf.writestr(n, b)
    path.write_bytes(buf.getvalue())

    with pytest.raises(ValueError, match="incompatible contract"):
        read_archive(path)

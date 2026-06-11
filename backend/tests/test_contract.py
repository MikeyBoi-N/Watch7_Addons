"""The Python contract mirror must not drift from the language-neutral JSON in /schema."""

import json

import pytest

from vesper.contract import (
    CONTRACT_VERSION,
    STATUS_VALUES,
    STREAM_SCHEMAS,
    ClockAnchor,
    Manifest,
    is_compatible,
)
from vesper.io.synthetic import synthesize_session


def test_stream_schemas_match_json(schema_dir):
    data = json.loads((schema_dir / "stream-schemas.json").read_text(encoding="utf-8"))
    assert data["contract_version"] == CONTRACT_VERSION
    assert data["enums"]["status"] == STATUS_VALUES

    json_streams = data["streams"]
    assert set(json_streams) == set(STREAM_SCHEMAS), "stream name set differs"
    for name, cols in STREAM_SCHEMAS.items():
        py = [(c.name, c.dtype, c.required) for c in cols]
        js = [(c["name"], c["dtype"], c.get("required", False)) for c in json_streams[name]["columns"]]
        assert py == js, f"column spec drift in stream {name}: python={py} json={js}"


def test_version_compatibility():
    assert is_compatible(CONTRACT_VERSION)
    assert is_compatible("1.99.0")
    assert not is_compatible("2.0.0")
    assert not is_compatible("0.9.0")


def test_manifest_roundtrip():
    session = synthesize_session()
    d = session.manifest.to_dict()
    again = Manifest.from_dict(d)
    assert again.session_id == session.manifest.session_id
    assert again.contract_version == CONTRACT_VERSION
    assert again.provenance.clinical is False


def test_manifest_rejects_future_major():
    session = synthesize_session()
    d = session.manifest.to_dict()
    d["contract_version"] = "2.0.0"
    with pytest.raises(ValueError):
        Manifest.from_dict(d)


def test_clock_mono_to_unix():
    clk = ClockAnchor(anchor_mono_ns=1_000_000_000, anchor_unix_ms=1_700_000_000_000)
    # 1 second later in mono -> 1000 ms later in wall clock
    assert clk.mono_to_unix_ms(2_000_000_000) == pytest.approx(1_700_000_001_000)

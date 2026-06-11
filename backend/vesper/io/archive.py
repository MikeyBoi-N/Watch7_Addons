"""Read/write the canonical on-disk session archive (docs/data-contract.md §4).

Layout: a ZIP named ``vesper-session-<id>.zip`` containing ``manifest.json`` plus one
``<stream>.csv.gz`` per signal stream. The per-stream ``sha256`` in the manifest is computed over
the **uncompressed** CSV bytes, so re-gzipping never invalidates it.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from vesper.contract import (
    STREAM_SCHEMAS,
    Manifest,
    Session,
    Stream,
    StreamInfo,
)

MANIFEST_NAME = "manifest.json"


def _caster(dtype: str):
    if dtype == "int64":
        return lambda s: np.int64(s)
    if dtype == "int32":
        return lambda s: np.int32(s)
    if dtype == "int8":
        return lambda s: np.int8(s)
    if dtype == "float32":
        return lambda s: np.float32(s)
    if dtype.startswith("enum:"):
        return str
    return str


def _column_dtype(stream_name: str, col: str) -> str:
    for c in STREAM_SCHEMAS.get(stream_name, []):
        if c.name == col:
            return c.dtype
    return "str"  # forward-compatible: unknown columns pass through as strings


def _stream_to_csv_bytes(stream: Stream) -> bytes:
    """Serialize a Stream to CSV bytes in canonical column order. Optional columns omitted if absent."""
    order = [c.name for c in STREAM_SCHEMAS[stream.name] if c.name in stream.columns]
    # Preserve any extra (forward-compat) columns after the known ones.
    order += [k for k in stream.columns if k not in order]
    n = len(stream)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(order)
    cols = [stream.columns[name] for name in order]
    for i in range(n):
        writer.writerow([_fmt(col[i]) for col in cols])
    return buf.getvalue().encode("utf-8")


def _fmt(v) -> str:
    if isinstance(v, (np.floating, float)):
        if np.isnan(v):
            return ""
        # Compact but lossless-enough for float32 sources.
        return repr(float(v))
    return str(v)


def _csv_bytes_to_stream(stream_name: str, data: bytes) -> Stream:
    text = data.decode("utf-8")
    reader = csv.reader(io.StringIO(text))
    header = next(reader, [])
    rows = list(reader)
    columns: dict[str, np.ndarray] = {}
    for j, col in enumerate(header):
        dtype = _column_dtype(stream_name, col)
        cast = _caster(dtype)
        raw = [r[j] if j < len(r) else "" for r in rows]
        if dtype.startswith("float"):
            arr = np.array([np.float32(x) if x != "" else np.float32("nan") for x in raw], dtype=np.float32)
        elif dtype.startswith("int"):
            np_dtype = np.int64 if dtype == "int64" else (np.int32 if dtype == "int32" else np.int8)
            arr = np.array([np_dtype(x) for x in raw], dtype=np_dtype) if raw else np.array([], dtype=np_dtype)
        else:
            arr = np.array([cast(x) for x in raw], dtype="U16") if raw else np.array([], dtype="U16")
        columns[col] = arr
    return Stream(stream_name, columns)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_archive(path: str | Path, manifest: Manifest, streams: dict[str, Stream]) -> Path:
    """Write a session archive. Fills/overwrites each manifest stream entry's rows + sha256."""
    path = Path(path)
    stream_infos: dict[str, StreamInfo] = {s.name: s for s in manifest.streams}
    new_infos: list[StreamInfo] = []
    payloads: dict[str, bytes] = {}

    for name, stream in streams.items():
        csv_bytes = _stream_to_csv_bytes(stream)
        digest = sha256_hex(csv_bytes)
        payloads[name] = gzip.compress(csv_bytes, mtime=0)
        info = stream_infos.get(name) or StreamInfo(name=name, file=f"{name}.csv.gz", rows=0)
        info.file = f"{name}.csv.gz"
        info.rows = len(stream)
        info.sha256 = digest
        if info.channels is None and name == "ppg":
            info.channels = [c for c in ("ppg_green", "ppg_red", "ppg_ir") if c in stream.columns]
        new_infos.append(info)

    manifest.streams = new_infos
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr(MANIFEST_NAME, json.dumps(manifest.to_dict(), indent=2))
        for name, blob in payloads.items():
            zf.writestr(f"{name}.csv.gz", blob)
    return path


def read_archive(path: str | Path, verify: bool = True) -> Session:
    """Read a session archive into a Session. Verifies contract major version and (optionally) hashes."""
    path = Path(path)
    with zipfile.ZipFile(path, "r") as zf:
        manifest = Manifest.from_dict(json.loads(zf.read(MANIFEST_NAME)))  # raises on bad major version
        streams: dict[str, Stream] = {}
        for info in manifest.streams:
            try:
                blob = zf.read(info.file)
            except KeyError as e:
                raise FileNotFoundError(f"manifest lists {info.file} but it is missing from {path}") from e
            csv_bytes = gzip.decompress(blob)
            if verify and info.sha256:
                got = sha256_hex(csv_bytes)
                if got != info.sha256:
                    raise ValueError(
                        f"integrity check failed for stream {info.name}: "
                        f"manifest sha256={info.sha256[:12]}… actual={got[:12]}…"
                    )
            stream = _csv_bytes_to_stream(info.name, csv_bytes)
            if verify and len(stream) != info.rows:
                raise ValueError(
                    f"row count mismatch for stream {info.name}: manifest={info.rows} actual={len(stream)}"
                )
            streams[info.name] = stream
    return Session(manifest=manifest, streams=streams)

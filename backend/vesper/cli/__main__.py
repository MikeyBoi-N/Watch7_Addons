"""`vesper` CLI: generate synthetic sessions, analyze archives, inspect capability reports.

Examples:
    vesper synth --out session.zip --minutes 5 --augmentation 0.5
    vesper analyze session.zip --height-m 1.75
    vesper capability my-watch-capabilities.json
"""

from __future__ import annotations

import argparse
import json
import sys

from vesper import __version__
from vesper.analyze import analyze_session
from vesper.contract import CONTRACT_VERSION
from vesper.io.archive import read_archive, write_archive
from vesper.io.capability import load_capability_report
from vesper.io.synthetic import SyntheticConfig, synthesize_session


def _cmd_synth(args: argparse.Namespace) -> int:
    cfg = SyntheticConfig(
        duration_s=args.minutes * 60.0,
        hr_bpm=args.hr,
        rmssd_ms=args.rmssd,
        augmentation=args.augmentation,
        include_ecg=args.ecg,
        motion_bursts=args.motion_bursts,
        seed=args.seed,
    )
    session = synthesize_session(cfg)
    out = write_archive(args.out, session.manifest, session.streams)
    print(f"wrote {out}  (streams: {', '.join(session.streams)})")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    session = read_archive(args.archive)
    report = analyze_session(
        session,
        height_m=args.height_m,
        vascular_engine=args.engine,
        ptt_distance_m=args.ptt_distance_m,
    )
    text = json.dumps(report.to_dict(), indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote report to {args.out}")
    else:
        print(text)
    return 0


def _cmd_capability(args: argparse.Namespace) -> int:
    report = load_capability_report(args.report)
    print(report.summary())
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    session = read_archive(args.archive, verify=True)
    print(f"OK: {session.manifest.session_id}  contract={session.manifest.contract_version}")
    for name, s in session.streams.items():
        print(f"  {name}: {len(s)} rows  (~{s.estimate_fs():.1f} Hz)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vesper", description=f"Vesper {__version__} (contract {CONTRACT_VERSION})")
    p.add_argument("--version", action="version", version=f"vesper {__version__} / contract {CONTRACT_VERSION}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synth", help="write a synthetic session archive")
    s.add_argument("--out", required=True)
    s.add_argument("--minutes", type=float, default=5.0)
    s.add_argument("--hr", type=float, default=60.0)
    s.add_argument("--rmssd", type=float, default=42.0)
    s.add_argument("--augmentation", type=float, default=0.35)
    s.add_argument("--ecg", action="store_true", help="include a time-aligned ECG stream")
    s.add_argument("--motion-bursts", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=_cmd_synth)

    a = sub.add_parser("analyze", help="run the full pipeline on an archive")
    a.add_argument("archive")
    a.add_argument("--height-m", type=float, default=None, help="subject height (m), enables Stiffness Index")
    a.add_argument("--engine", default="morphology", choices=["morphology", "pyppg"])
    a.add_argument("--ptt-distance-m", type=float, default=None)
    a.add_argument("--out", default=None)
    a.set_defaults(func=_cmd_analyze)

    c = sub.add_parser("capability", help="summarize a Milestone 0 capability report")
    c.add_argument("report")
    c.set_defaults(func=_cmd_capability)

    v = sub.add_parser("validate", help="read+verify an archive")
    v.add_argument("archive")
    v.set_defaults(func=_cmd_validate)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

from __future__ import annotations

import argparse
import json

from .demo import run_demo
from .reclaim import SnapshotBackfiller, SnapshotCodec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cadencepool")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("demo", help="run the four observable product flows")
    inspect_parser = subparsers.add_parser("inspect", help="inspect a v1 or v2 pool snapshot")
    inspect_parser.add_argument("snapshot")
    backfill_parser = subparsers.add_parser(
        "backfill", help="resumably add v2 certificates to a v1 snapshot"
    )
    backfill_parser.add_argument("source", help="read-only v1 snapshot")
    backfill_parser.add_argument("destination", help="v2 snapshot to publish")
    backfill_parser.add_argument("--journal", help="progress journal (default: DESTINATION.journal)")
    backfill_parser.add_argument("--report", help="write the migration/corruption/unprocessed report here")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), indent=2, sort_keys=True, allow_nan=True))
        return 0
    if args.command == "backfill":
        result = SnapshotBackfiller(
            args.source,
            args.destination,
            journal_path=args.journal,
            report_path=args.report,
        ).run()
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True, allow_nan=True))
        return 0
    pool = SnapshotCodec.load(args.snapshot)
    print(json.dumps(pool.audit(), indent=2, sort_keys=True))
    return 0


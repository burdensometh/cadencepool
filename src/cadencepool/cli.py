from __future__ import annotations

import argparse
import json

from .demo import run_demo
from .reclaim import SnapshotCodec


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cadencepool")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("demo", help="run the four observable product flows")
    fanout_parser = subparsers.add_parser(
        "fanout", help="run the one-view/two-successors scatter-merge flow"
    )
    fanout_parser.add_argument(
        "snapshot", nargs="?", default=None, help="optional path for the reopened snapshot"
    )
    inspect_parser = subparsers.add_parser("inspect", help="inspect a v1 or v2 pool snapshot")
    inspect_parser.add_argument("snapshot")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), indent=2, sort_keys=True, allow_nan=True))
        return 0
    if args.command == "fanout":
        from .fanout import run_fanout_scenario

        print(json.dumps(run_fanout_scenario(args.snapshot), indent=2, sort_keys=True, allow_nan=True))
        return 0
    pool = SnapshotCodec.load(args.snapshot)
    print(json.dumps(pool.audit(), indent=2, sort_keys=True))
    return 0


#!/usr/bin/env python3
"""Run the A02 fan-out contract end to end and check it against the reference.

Usage (from the repository root):

    PYTHONPATH=src python examples/fanout_reference_check.py [snapshot.json]

Exits non-zero if any contract invariant fails. This script only uses the
CadencePool public API and the standard library.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from cadencepool.fanout import run_fanout_scenario


def main(argv: list[str]) -> int:
    snapshot = argv[1] if len(argv) > 1 else None
    report = run_fanout_scenario(snapshot)

    failures: list[str] = []

    def check(name: str, condition: bool, detail: object = "") -> None:
        status = "PASS" if condition else "FAIL"
        print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
        if not condition:
            failures.append(name)

    modes = report["codec_modes"]["block_modes"]
    check("mixed quantized + lossless block modes",
          modes == ["lossless", "quantized"], modes)

    dup = report["duplicate_delivery"]
    check("repeat delivery deduplicated",
          dup["duplicate_flag"] and dup["merged_unchanged"])

    conflict = report["identity_conflict"]
    check("same identity / changed content conflicts",
          conflict["raised"] and conflict.get("error_type") == "ConflictError")

    reopen = report["snapshot_reopen"]
    check("snapshot reopen preserves per-position provenance",
          reopen["provenance_matches_before_close"])
    check("reopened shared activation is leaseable",
          reopen["shared_activation_lease_ok"])
    check("reopened provenance lists both valid successors per position",
          all(sources == ["successor-a", "successor-b"]
              for sources in reopen["provenance"].values()),
          reopen["provenance"])

    cancel = report["cancel_one_successor"]
    check("cancel withdraws only successor-a",
          cancel["cancelled"] and cancel["matches_remaining_successor_b"])
    check("other contribution provenance keeps successor-b only",
          all(sources == ["successor-b"]
              for sources in cancel["remaining_provenance"].values()))
    check("shared activation survives successor cancellation",
          cancel["shared_activation_lease_after_cancel_ok"])

    ref = report["independent_reference"]
    decoded_err = ref["vs_reference_on_decoded_view"]["max_absolute"]
    original_err = ref["vs_reference_on_original_view"]["max_absolute"]
    check("merged result matches independent reference on decoded view",
          decoded_err < 1e-12, f"max_abs={decoded_err}")
    check("merged result matches independent reference on original view",
          original_err < 1e-12, f"max_abs={original_err}")

    print("\nFull JSON report:")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=True))

    if failures:
        print(f"\n{len(failures)} check(s) failed: {failures}", file=sys.stderr)
        return 1
    print("\nAll fan-out contract checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

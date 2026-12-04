"""CI gate for the six-checks count in DELIVERABLE_1_METHODS.md (goal item 4b).

The methods paper reports that 12 of 27 withdrawn claims would have been caught by one of
the six preamble checks. That figure was previously asserted and had to be withdrawn; it is
now computed by CHECK_MAPPING.py. This test makes the computation a build gate, so the
figure cannot drift from the table without a failure.

Asserts:
  - exactly 27 claims
  - every claim names a check in C1..C6 or None
  - no duplicate claim numbers and no gaps in 1..27
  - the caught count is 12
  - the per-check counts match the paper's Appendix B

Exit 0 on pass, 1 on any failure.
"""
from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

EXPECTED_CAUGHT = 12
EXPECTED_TOTAL = 27
EXPECTED_PER_CHECK = {"C1": 0, "C2": 1, "C3": 0, "C4": 2, "C5": 8, "C6": 1}
EXPECTED_NONE = 15


def load():
    spec = importlib.util.spec_from_file_location("cf", HERE / "CHECK_MAPPING.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    mod = load()
    claims = mod.CLAIMS
    fails = []

    if len(claims) != EXPECTED_TOTAL:
        fails.append(f"claim count {len(claims)} != {EXPECTED_TOTAL}")

    numbers = [c[0] for c in claims]
    if numbers != list(range(1, EXPECTED_TOTAL + 1)):
        fails.append("claim numbers are not exactly 1..27 in order")

    for i, name, chk, why in claims:
        if chk is not None and chk not in EXPECTED_PER_CHECK:
            fails.append(f"claim {i} names unknown check {chk!r}")
        if not why:
            fails.append(f"claim {i} has no killing test recorded")

    counts = Counter(c[2] for c in claims)
    for chk, want in EXPECTED_PER_CHECK.items():
        got = counts.get(chk, 0)
        if got != want:
            fails.append(f"{chk}: {got} != expected {want}")
    if counts.get(None, 0) != EXPECTED_NONE:
        fails.append(f"uncaught: {counts.get(None, 0)} != expected {EXPECTED_NONE}")

    caught = sum(v for k, v in counts.items() if k)
    if caught != EXPECTED_CAUGHT:
        fails.append(f"caught {caught} != expected {EXPECTED_CAUGHT}")

    print(f"claims: {len(claims)}")
    print("per check: " + ", ".join(f"{c}={counts.get(c, 0)}"
                                    for c in sorted(EXPECTED_PER_CHECK)))
    print(f"uncaught: {counts.get(None, 0)}")
    print(f"caught by at least one check: {caught} of {len(claims)}")

    if fails:
        print("\nFAILURES:")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("\nPASS: the paper's figures match the table")
    return 0


if __name__ == "__main__":
    sys.exit(main())

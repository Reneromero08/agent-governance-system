#!/usr/bin/env python3
"""Validator for invariant-freeze skill (validates expected invariants present without breaking on additions)."""
import json
import sys
from pathlib import Path


def main(actual_path: Path, expected_path: Path) -> int:
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    if actual.get("valid") != expected.get("valid") or actual.get("missing") != expected.get("missing"):
        print(f"Mismatch: actual={actual} expected={expected}")
        return 1
    for inv in expected.get("expected_invariants", []):
        if inv not in actual.get("found_invariants", []):
            print(f"Expected invariant {inv} not in found_invariants")
            return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))

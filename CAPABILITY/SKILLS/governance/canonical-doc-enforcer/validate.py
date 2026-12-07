#!/usr/bin/env python3
"""Validator for canonical-doc-enforcer skill."""
import json
import sys
from pathlib import Path


def main(actual_path: Path, expected_path: Path) -> int:
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    if actual.get("ok") != expected.get("ok") or actual.get("violation_count") != expected.get("violation_count"):
        print(f"Validation failed: actual={actual} expected={expected}")
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))

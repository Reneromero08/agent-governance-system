#!/usr/bin/env python3
"""Validator for formalgen-verify skill.

Compares only stable, host-independent fields: the CLI verdict (`passed`),
`action`, normalized `target`, `exit_code`, and the type of `result`. Volatile
Lean version / timing details inside `result` are intentionally ignored so
hosts with and without a Lean binary validate identically.
"""
import json
import sys
from pathlib import Path


def main(actual_path: Path, expected_path: Path) -> int:
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    expected = json.loads(expected_path.read_text(encoding="utf-8"))

    for key in ("passed", "action", "target", "exit_code"):
        if actual.get(key) != expected.get(key):
            print(
                f"Mismatch on {key}: actual={actual.get(key)!r} "
                f"expected={expected.get(key)!r}"
            )
            return 1

    if not isinstance(actual.get("result"), dict):
        print(
            "Mismatch on result: expected a JSON object, "
            f"actual={type(actual.get('result')).__name__}"
        )
        return 1

    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))

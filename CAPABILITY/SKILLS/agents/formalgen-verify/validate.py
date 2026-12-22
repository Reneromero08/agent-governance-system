#!/usr/bin/env python3
"""Validator for formalgen-verify skill.

Successful certification requires a live Lean kernel verdict. Ignore timing
and other volatile details.
"""
import json
import sys
from pathlib import Path


def main(actual_path: Path, expected_path: Path) -> int:
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    result = actual.get("result")
    if not isinstance(result, dict):
        print("Mismatch on result: expected a JSON object")
        return 1

    for key in ("passed", "action", "target", "exit_code"):
        if type(actual.get(key)) is not type(expected.get(key)) or actual.get(key) != expected.get(key):
            print(
                f"Mismatch on {key}: actual={actual.get(key)!r} "
                f"expected={expected.get(key)!r}"
            )
            if result.get("failures"):
                print("FormalGen failures:", str(result["failures"])[:500])
            if result.get("error"):
                print("FormalGen error:", result["error"], str(result.get("detail", ""))[-500:])
            return 1

    if expected.get("action") == "certify" and expected.get("passed") is True and (
        result.get("passed") is not True or result.get("lean_kernel_verified") is not True
    ):
        print("Successful certification requires passed=true and lean_kernel_verified=true")
        return 1

    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))

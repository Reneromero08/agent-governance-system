#!/usr/bin/env python3
"""Validator for prose-ablation skill (mode-aware; ignores fragile line/byte counts)."""
import json
import sys
from pathlib import Path


def _plan_mismatch(actual, expected):
    for key in ("mode", "accepted", "judge_valid", "cross_family_judge", "seed"):
        if actual.get(key) != expected.get(key):
            return f"{key}: actual={actual.get(key)!r} expected={expected.get(key)!r}"
    if actual.get("blind_schedule") != expected.get("blind_schedule"):
        return (
            f"blind_schedule: actual={actual.get('blind_schedule')!r} "
            f"expected={expected.get('blind_schedule')!r}"
        )
    actual_paths = [
        (entry.get("path"), entry.get("exists"))
        for entry in actual.get("prose_inventory", [])
    ]
    expected_paths = [
        (entry.get("path"), entry.get("exists"))
        for entry in expected.get("prose_inventory", [])
    ]
    if actual_paths != expected_paths:
        return f"prose_inventory paths: actual={actual_paths!r} expected={expected_paths!r}"
    return None


def _score_mismatch(actual, expected):
    for key in (
        "mode",
        "accepted",
        "judge_valid",
        "cross_family_judge",
        "full_vs_minimal_lift",
        "domain_vs_minimal_lift",
        "recommendation",
    ):
        if actual.get(key) != expected.get(key):
            return f"{key}: actual={actual.get(key)!r} expected={expected.get(key)!r}"
    return None


def main(actual_path: Path, expected_path: Path) -> int:
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    mode = expected.get("mode")
    if mode == "plan":
        mismatch = _plan_mismatch(actual, expected)
    elif mode == "score":
        mismatch = _score_mismatch(actual, expected)
    else:
        print(f"Invalid expected mode: {mode!r}")
        return 1
    if mismatch is not None:
        print(f"Mismatch on {mismatch}")
        return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))

#!/usr/bin/env python3
"""Validator for correct-escalate skill (compares deterministic ladder verdict fields)."""
import json
import sys
from pathlib import Path


def main(actual_path: Path, expected_path: Path) -> int:
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    for key in (
        "mistake_id",
        "proposed_layer",
        "ladder_rank",
        "accepted",
        "rejection_reasons",
        "prune_prose_candidates",
        "escalation_verdict",
    ):
        if actual.get(key) != expected.get(key):
            print(
                f"Mismatch on {key}: actual={actual.get(key)!r} "
                f"expected={expected.get(key)!r}"
            )
            return 1
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))

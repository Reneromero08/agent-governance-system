#!/usr/bin/env python3
"""Validator for interrogate-diff skill (checks proof filter, counts, ids, and artifact hash)."""
import json
import sys
from pathlib import Path


def main(actual_path: Path, expected_path: Path) -> int:
    actual = json.loads(actual_path.read_text(encoding="utf-8"))
    expected = json.loads(expected_path.read_text(encoding="utf-8"))

    for key in ("cross_family_verified", "execute_commands", "survived_count", "discarded_count", "artifact_sha256"):
        if actual.get(key) != expected.get(key):
            print(
                f"Mismatch on {key}: actual={actual.get(key)!r} "
                f"expected={expected.get(key)!r}"
            )
            return 1

    actual_survived_ids = [f.get("id") for f in actual.get("survived_findings", [])]
    expected_survived_ids = [f.get("id") for f in expected.get("survived_findings", [])]
    if actual_survived_ids != expected_survived_ids:
        print(
            f"Mismatch on survived ids: actual={actual_survived_ids!r} "
            f"expected={expected_survived_ids!r}"
        )
        return 1

    actual_discarded_ids = [f.get("id") for f in actual.get("discarded_speculation", [])]
    expected_discarded_ids = [f.get("id") for f in expected.get("discarded_speculation", [])]
    if actual_discarded_ids != expected_discarded_ids:
        print(
            f"Mismatch on discarded ids: actual={actual_discarded_ids!r} "
            f"expected={expected_discarded_ids!r}"
        )
        return 1

    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))

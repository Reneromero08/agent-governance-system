"""Verify a reviewed Compass environment separately from the original baselines.

Run from the Lab with python3 -B -m _refactor.compass_compatibility.
This reads Git and the checkout. It neither runs studies nor updates pins.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from . import replay_audit as replay


REVIEW = Path(__file__).with_name("compass_compatibility_v1.json")


def fingerprint(manifest):
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def check_case(case, original, current, review, revision, cache):
    """Require the exact historical and reviewed trees, even for receipt changes."""
    replay.verify_history(case, original, cache)
    if review is None:
        if current != original:
            raise ValueError("unreviewed change to an original case")
        return 0
    if fingerprint(original) != review["original"]:
        raise ValueError("historical manifest differs from review")
    if original["recorded"] != current["recorded"]:
        raise ValueError("recorded Python inputs changed")
    if original["support"].keys() != current["support"].keys():
        raise ValueError("support inventory changed")
    if not original["supplemental"].keys() <= current["supplemental"].keys():
        raise ValueError("supplemental input removed")
    receipts = 0
    for path, expected in original["support"].items():
        observed = current["support"][path]
        if expected == observed or path == "FORMALGEN/cli.py":
            continue
        if path not in original["records"] or not replay.verified_receipt_fields(
                Path(path), case.revision, expected, observed):
            raise ValueError(f"non-receipt evidence or support change: {path}")
        receipts += 1
    candidate = dict(current, revision=revision)
    if fingerprint(candidate) != review["current"]:
        raise ValueError("live files or coverage differ from review")
    replay.verify_history(replace(case, revision=revision), candidate, cache)
    return receipts


def main():
    try:
        if REVIEW.is_symlink():
            raise ValueError("redirected compatibility review")
        review = json.loads(REVIEW.read_bytes())
        if review["schema"] != "lab.compass.compatibility.v1":
            raise ValueError("unexpected review schema")
        cases = review["cases"]
        if not cases or set(cases) - replay.CASES.keys():
            raise ValueError("invalid review cases")
        info = replay.live()
        cache = {}
        receipts = 0
        for name, case in replay.CASES.items():
            try:
                receipts += check_case(case, replay.read_manifest(name), replay.snapshot(info, case),
                                       cases.get(name), review["revision"], cache)
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{name}: {exc}") from exc
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"Verified {len(replay.CASES)} historical manifests, "
          f"{len(replay.CASES) - len(cases)} unchanged and {len(cases)} reviewed "
          f"at {review['revision'][:9]} ({receipts} receipt-only differences).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

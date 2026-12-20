"""No experiment code is executed by the compatibility checks."""
from copy import deepcopy
from dataclasses import replace
import json
from unittest.mock import patch

import pytest

from _refactor import compass_compatibility as compat

replay = compat.replay


def inputs():
    case = replay.CASES["challenge_memory"]
    original = replay.read_manifest("challenge_memory")
    current = deepcopy(original)
    revision = "a" * 40
    review = dict(original=compat.fingerprint(original),
                  current=compat.fingerprint(dict(current, revision=revision)))
    return case, original, current, review, revision, {}


def test_both_snapshots_require_git_verification():
    args = inputs()
    with patch.object(replay, "verify_history") as verify:
        assert compat.check_case(*args) == 0
        assert verify.call_count == 2
        assert verify.call_args.args[0] == replace(args[0], revision=args[4])
        verify.side_effect = [1, ValueError("bad blob")]
        with pytest.raises(ValueError, match="bad blob"):
            compat.check_case(*args)


@pytest.mark.parametrize("section", ["recorded", "supplemental", "support"])
def test_changed_input_cannot_inherit_approval(section):
    args = inputs()
    paths = args[2][section]
    paths[next(iter(paths))] = "b" * 64
    with patch.object(replay, "verify_history"):
        with pytest.raises(ValueError):
            compat.check_case(*args)


def test_even_reviewed_pin_cannot_authorize_changed_measurements():
    case, old, new, reviewed, rev, cache = inputs()
    new["support"][old["records"][0]] = "b" * 64
    reviewed["current"] = compat.fingerprint(dict(new, revision=rev))
    with patch.object(replay, "verify_history"), patch.object(
            replay, "verified_receipt_fields", return_value=[]) as fields:
        with pytest.raises(ValueError, match="non-receipt"):
            compat.check_case(case, old, new, reviewed, rev, cache)
        fields.return_value = ["receipt.receipt_hash"]
        assert compat.check_case(case, old, new, reviewed, rev, cache) == 1
        with pytest.raises(ValueError, match="unreviewed"):
            compat.check_case(case, old, new, None, rev, cache)


def test_review_covers_exactly_the_fifteen_cases_and_original_manifests():
    review = json.loads(compat.REVIEW.read_bytes())
    assert set(replay.CASES) - review["cases"].keys() == {
        "coherent_substitution", "spectral_150_160", "spectral_160_170", "partial_trust"}
    for name, row in review["cases"].items():
        assert row["original"] == compat.fingerprint(replay.read_manifest(name))

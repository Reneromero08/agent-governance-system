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


def test_upgrade_checks_live_bytes_before_using_any_old_pin():
    case, _, live, _, rev, cache = inputs()
    name = "CAT_CAS/_lib/lean/lean-toolchain"
    live["support"][name] = "b" * 64
    with pytest.raises(ValueError, match="Historical mismatch"):
        compat.verify_upgrade(case, live, rev, cache)


def test_recorded_inputs_are_never_toolchain_deltas():
    case, _, live, _, rev, cache = inputs()
    path = next(iter(live["recorded"]))
    with patch.object(compat, "UPGRADE_PATHS", {compat.Path(path)}), patch.object(replay, "verify_history"):
        with pytest.raises(ValueError, match="overlaps"):
            compat.verify_upgrade(case, live, rev, cache)


def test_apply_migration_preserves_evidence_and_live_snapshot():
    case, _, live, _, rev, cache = inputs()
    original = deepcopy(live)
    name = "CAT_CAS/_lib/lean/lean-toolchain"
    old_pin = "c" * 64
    with patch.object(compat, "UPGRADE_PATHS", {compat.Path(name)}), \
            patch.object(replay, "verify_history") as verify, \
            patch.object(replay, "revision_blobs", return_value={compat.Path(name): "blob"}), \
            patch.object(replay, "blob_hashes", return_value={"blob": old_pin}):
        prior = compat.verify_upgrade(case, live, rev, cache)
        assert verify.call_args.args[0].revision == compat.LEAN_UPGRADE
    assert live == original
    original["support"][name] = old_pin
    assert prior == original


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

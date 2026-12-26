"""Provenance checks use real Git revisions. No experiment or manifest is written."""
from copy import deepcopy
from unittest.mock import patch

import pytest

from _tools import compass_history as history

replay = history.replay


def sample(name):
    case = replay.CASES[name]
    current = replay.read_manifest(name)
    current["supplemental"].update({history.ABC: "", history.EQUATIONS: ""})
    blobs = replay.revision_blobs(history.BRIDGE, replay.frozen_files(current))
    digests = replay.blob_hashes(sorted(set(blobs.values())))
    for group in ("recorded", "support", "supplemental"):
        for path in current[group]:
            current[group][path] = digests[blobs[history.Path(path)]]
    return case, current


@pytest.mark.parametrize("name", ["blind_refinement", "strategy_audit"])
def test_both_dependency_sets_roundtrip_and_keep_the_original_failure(name):
    case, live = sample(name)
    saved = deepcopy(live)
    with pytest.raises(ValueError, match="Historical mismatch"):
        history.at_revision(case, live, history.original.LEAN_UPGRADE, {})
    old = history.before_workers(name, case, live, {})
    history.at_revision(case, old, history.original.LEAN_UPGRADE, {})
    assert live == saved
    assert old["recorded"] == saved["recorded"]
    assert old["records"] == saved["records"]
    assert set(replay.frozen_files(saved)) - set(replay.frozen_files(old)) == {history.Path(history.ABC)}
    expected = {history.PIPE, history.CERT, history.EQUATIONS}
    if name in history.USES_CLI:
        expected.add(history.CLI)
    files = replay.frozen_files(saved)
    assert {str(p) for p, v in replay.frozen_files(old).items() if files[p] != v} == expected


def test_live_changes_fail_before_any_reconstruction():
    name = "strategy_audit"
    case, live = sample(name)
    with patch.object(history, "reconstruct") as back:
        for group, path in (("supplemental", history.ABC), ("support", history.CLI),
                            ("recorded", next(iter(live["recorded"]))),
                            ("support", live["records"][0])):
            changed = deepcopy(live)
            changed[group][path] = "0" * 64
            with pytest.raises(ValueError, match="Historical mismatch"):
                history.before_workers(name, case, changed, {})
        back.assert_not_called()


def test_receipts_and_reclassified_helpers_cannot_be_translated():
    _, live = sample("blind_refinement")
    with pytest.raises(ValueError, match="overlaps"):
        history.reconstruct(live, history.WORKERS, {}, supplemental={live["records"][0]})
    moved = live["supplemental"].pop(history.ABC)
    live["support"][history.ABC] = moved
    with pytest.raises(ValueError, match="dependency role"):
        history.reconstruct(live, history.WORKERS, {}, supplemental={history.ABC}, added=history.ABC)


def test_intermediate_tooling_snapshot_is_required():
    case, live = sample("blind_refinement")
    with patch.object(history, "at_revision", side_effect=[None, ValueError("intermediate mismatch")]) as check:
        with pytest.raises(ValueError, match="intermediate mismatch"):
            history.before_workers("blind_refinement", case, live, {})
        assert [call.args[2] for call in check.call_args_list] == [history.BRIDGE, history.WORKERS]

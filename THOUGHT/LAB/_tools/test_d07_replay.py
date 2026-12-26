from copy import deepcopy
import json

import pytest

from _lib.verification import preflight
from _tools import d07_replay as replay


def test_offline_inventory_and_variant_graph():
    assert replay.verify() == ({replay.BASE: 256, replay.SEGMENTED: 640}, 32)
    files = {**replay.registry(), replay.INDEX: replay.PIN}
    links = list(replay.links(files))
    assert len(links) == 17 and all(r["kind"] == "pinned offline inputs" for r in links)
    assert [r["receipt"] for r in links if r["receipt"]] == [replay.RECEIPT]
    segmented = links[1]["target"]
    assert sum(r["target"] == segmented for r in links) == 16
    files[segmented] = "wrong"
    assert sum(r["kind"] == "input drift" for r in replay.links(files)) == 16


def test_missing_extra_forged_and_false_checks():
    ok = dict(passed=True, failures=[], checks={"a": dict(name="a", passed=True)})
    assert preflight.check_inventory(ok, ["a"]) == 1
    for required in ([], ["a", "a"], ["a", "b"], ["b"]):
        with pytest.raises(ValueError):
            preflight.check_inventory(ok, required)
    for change in (dict(name="b"), dict(passed=1), dict(passed=False)):
        bad = deepcopy(ok)
        bad["checks"]["a"].update(change)
        with pytest.raises(ValueError):
            preflight.check_inventory(bad, ["a"])
    with pytest.raises(ValueError):
        preflight.check_inventory(dict(ok, failures=["a"]), ["a"])


def test_historical_crlf_is_a_specific_receipt_check():
    raw = replay.inputs(replay.lab_root(), replay.registry())
    names = replay.checklist(raw[replay.BASE + replay.TARGET])
    receipt = replay.decode(raw[replay.RECEIPT])
    receipt["artifact_identity"]["grammar_file_sha256"] = "f"*64
    modified = {**raw, replay.RECEIPT: json.dumps(receipt).encode()}
    with pytest.raises(ValueError, match="digest mismatch"):
        replay.review_receipt(modified, names)
    receipt["live_invocation_count"] = 1
    modified[replay.RECEIPT] = json.dumps(receipt).encode()
    with pytest.raises(ValueError, match="verdict"):
        replay.review_receipt(modified, names)


def test_crossed_schedule_and_tampered_row_fail():
    pins = replay.registry()
    raw = replay.inputs(replay.lab_root(), pins)
    (folder, official, old), (_, _, other), *_ = replay.packages(pins)
    with pytest.raises(ValueError):
        replay.package(raw, folder, official, other)
    columns = replay.decode(raw[folder + replay.SCHEDULE + ".json"])["schedule_columns"]
    for value in (b"", raw[old].replace(b"alive_during_query", b"changed", 1)):
        with pytest.raises(ValueError):
            preflight.spatial_coverage(value, columns, segmented=False)
    with pytest.raises(ValueError):
        preflight.spatial_coverage(raw[old], columns, segmented=True)


def test_shared_schedule_checks_order_duplicate_ids_and_positions():
    headers = ["tuple_id", "execution_ordinal", "block_id", "block_local_position"]
    data = ("\t".join(headers) + "\na\t0\tx\t0\nb\t1\tx\t1\n").encode()
    def groups(raw):
        return preflight.schedule_blocks(raw, headers, count=2, width=2, fixed={})
    assert len(groups(data)["x"]) == 2
    for bad in (b"a\t1\tx\t1", b"b\t2\tx\t1", b"b\t1\tx\t0", b"b\t1\ty\t0"):
        with pytest.raises(ValueError):
            groups(data.replace(b"b\t1\tx\t1", bad))

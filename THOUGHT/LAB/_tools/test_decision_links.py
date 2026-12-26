"""Check register lineage and graph refusal paths on synthetic studies."""
import json

import pytest

from _tools import decision_links as links, research_gate as gate
from _tools.test_research_gate import fixture, encode, KEY, PREFIX, PLAN, RESULT, DATA


def test_verified_decision_has_both_edges_and_full_reasons():
    records, _, files = fixture()
    rows = links.replay(records, files)
    assert rows[0]["status"] == gate.REVIEW
    assert rows[0]["comparisons"]["coast"]["adjusted"] == 1
    assert rows[0]["comparisons"]["hills"]["costs"]["baseline"]["seconds"] == 1
    assert {(s, t, b) for s, t, _, b, *_ in links.edges(rows, "")} == {
        (RESULT, PLAN, "plan"), (RESULT, DATA, "evidence")}
    pairs = json.loads(files[DATA])
    for row in pairs["rows"].values():
        row.update(valid=False, signal=0, noise=1, uncertainty=6)
    files[DATA] = encode(pairs)
    with pytest.raises(ValueError, match="digest mismatch"):
        links.replay(records, files)
    records[RESULT] = encode(dict(json.loads(records[RESULT]), sha256=gate.digest(files[DATA])))
    row, = links.replay(records, files)
    assert row["status"] == gate.STOP and len(row["reasons"]) == 8


def test_historical_stop_and_open_successor_have_no_fabricated_receipts():
    records, _, _ = fixture()
    spec = json.loads(records[PLAN])
    stop = PREFIX + ".stop.json"
    past = dict(scope=spec["scope"], mechanism="former", prediction="old",
                holdouts=["earlier"], reason="over budget", evidence="private note")
    next_plan = PLAN.replace("001", "002")
    rows = links.replay({stop: encode(past), next_plan: encode(
        dict(spec, replaces=KEY, change="distinct mechanism"))}, {})
    assert [row["current"] for row in rows] == [False, True]
    assert rows[0]["note"] == "private note" and rows[1]["status"] == gate.OPEN
    assert list(links.edges(rows, ""))[0][:4] == (next_plan, stop, "decision", "successor")
    assert len(list(links.edges(rows, ""))) == 1


def test_incomplete_snapshot_fails(monkeypatch):
    records, _, _ = fixture()
    monkeypatch.setattr(gate, "git", lambda *args: b"")
    with pytest.raises(ValueError, match="differs"):
        links.links("a" * 40, records)


def test_scope_is_applied_after_replay(monkeypatch):
    records, _, files = fixture()
    monkeypatch.setattr(links, "pinned", lambda *args, registry=False: records if registry else files)
    assert links.links("a" * 40, {}, "forecast")[0]["name"] == KEY
    assert links.links("a" * 40, {}, "THOUGHT/LAB/weather")[0]["path"] == RESULT
    assert not links.links("a" * 40, {}, "weather2")
    files[DATA] += b"x"
    with pytest.raises(ValueError, match="digest mismatch"):
        links.links("a" * 40, {}, "weather2")

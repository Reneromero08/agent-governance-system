"""FRAME: calibration. Check the sealed Online Map replay and its observation order."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sys

import pytest

from CAT_CAS.tools import replay_online_map as online


def first_stream():
    with (online.HOME / "records.jsonl").open("rb") as source:
        return list(map(json.loads, islice(source, 96)))


def run_stream(rows):
    return online.stream(800, iter(rows), defaultdict(Counter), Counter(), [], [], sha256())


def test_forecasts_are_frozen_before_any_arm_pays(monkeypatch):
    events = []
    issue, buyer = online.State.issue, online.buyer

    def forecast(*args):
        events.append("issue")
        return issue(*args)

    def reveal(*args):
        events.append("buy")
        return buyer(*args)

    monkeypatch.setattr(online.State, "issue", forecast)
    monkeypatch.setattr(online, "buyer", reveal)
    result = run_stream(first_stream())
    assert events == ["buy"] * 16 + (["issue"] * 5 + ["buy"] * 5) * 80
    assert result["ref"] == 70
    assert result["switches"] == [41, 70]
    assert result["delays"] == {"coherent": [12, 11], "shuffled": [10, 9]}


def test_unpaired_answer_is_rejected():
    rows = first_stream()
    changed = rows[16]
    changed["truth"][1] ^= 1 << changed["mapped"]
    with pytest.raises(ValueError, match="Unpaired observations"):
        run_stream(rows)


def test_ties_clipping_and_segment_censoring():
    assert online.nearest(5, 2) == 3
    assert online.History().weight() == online.UNIT // 2
    assert online.History(Fraction(1)).weight() == online.UNIT
    assert online.History(Fraction(-1)).weight() == 0
    assert online.delay([False, True, True]) is None
    assert online.delay([True, False, True, True, True]) == 5


def test_changed_inherited_source_fails_before_scoring(monkeypatch):
    target = online.HOME.parent / "partial_trust" / "tracker.py"
    read = Path.read_bytes

    def changed(path):
        raw = read(path)
        return raw + b" " if path == target else raw

    monkeypatch.setattr(Path, "read_bytes", changed)
    monkeypatch.setattr(online, "replay", lambda *_: pytest.fail("Scored unverified data"))
    with pytest.raises(ValueError, match="Evidence drift: ../partial_trust/tracker.py"):
        online.check()


def test_blind_commitment_is_checked_separately(monkeypatch):
    monkeypatch.setattr(online, "replay", lambda *_: ({}, "0" * 64, 12800))
    with pytest.raises(ValueError, match="Blind forecast commitment"):
        online.check()


def test_exact_replay_without_experiment_imports():
    path, loaded = list(sys.path), set(sys.modules)
    outputs = online.check()
    assert sys.path == path
    assert not any("birth_of_a_compass" in name for name in set(sys.modules) - loaded)
    assert not (set(sys.modules) - loaded) & {"online", "map_scores", "paired_views", "shrinkage",
                                            "surfaces", "tracker", "beliefs", "blind_replay"}
    assert len(outputs["decisions.jsonl"].splitlines()) == 2560
    assert len(outputs["observed.jsonl"].splitlines()) == 3072
    assert sha256(outputs["results.json"]).hexdigest() == online.REPORT
    result = json.loads(outputs["results.json"])
    assert result["counts"]["purchases"] == 12800
    assert result["tracking_pass"] and result["forecast_pass"]
    assert result["delays"]["shuffled"]["censored"] == 1

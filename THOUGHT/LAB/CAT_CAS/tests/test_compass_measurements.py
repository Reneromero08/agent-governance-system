"""FRAME: calibration. Exercise both sealed journal layouts and the disclosure boundary."""
from fractions import Fraction
from hashlib import sha256
import json
import sys

import pytest

from CAT_CAS._lib import compass_measurements as measurement
from CAT_CAS._lib.compass_map import AREA, UNIT, History
from CAT_CAS._lib.compass_replay import encode, journal
from CAT_CAS.tools import replay_adaptive_memory as adaptive


def digest(data):
    return sha256(data).hexdigest()


def test_shared_history_agrees_with_exact_fractions_through_resets():
    history = History()
    g = v = Fraction()
    for step, k in enumerate([12, 16, *range(17), 2, 0, 1]):
        keep = Fraction(k, 16)
        paid, spread = (-1)**step * AREA // (step + 2), AREA // (step + 3)
        history = history.add(paid, spread, keep)
        g, v = keep*g + Fraction(paid, AREA), keep*v + Fraction(spread, AREA)
        assert Fraction(history.gain, history.denominator) == g
        assert Fraction(history.variance, history.denominator) == v
        weight = Fraction(1, 2) + g / (2 * (v + Fraction(1, 16)))
        assert history.weight() == min(UNIT, max(0, int(UNIT*weight + Fraction(1, 2))))


def test_supports_all_published_splits_and_resolves_named_siblings():
    inputs = measurement.Measurements()
    inputs.record(adaptive.HOME / "train_tape.json", adaptive.TRAIN)
    inputs.verify()
    assert len(inputs.pins) == 74
    assert measurement.LIB / "compass_replay.py" in inputs.pins
    assert measurement.ONLINE / "records.jsonl" in inputs.pins
    assert adaptive.HOME / "test_raw.jsonl" not in inputs.pins


def test_duplicate_and_escaping_sources_fail():
    for name in ("/etc/passwd", "../../outside", "./a.py", "../fixture/a.py"):
        with pytest.raises(ValueError, match="Invalid measurement path"):
            measurement.relative(measurement.COMPASS / "fixture", name)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        measurement.parse(b'{"sources":{"file.py":1,"file.py":2}}')


def test_verified_projection_rejects_an_inconsistent_but_rehashed_journal():
    home = measurement.COMPASS / "fixture"
    raw = journal([dict(s=7, i=0, zero=[48]*64, public=12, truth=[1, 0], q=0, mapped=1)])
    for paid, good in ((journal([[12, [[0, 1]]]]), True), (journal([[12, [[0, 0]]]]), False),
                       (b"", False), (b"[]\n[]\n", False)):
        tape = encode(dict(hashes={"input.py": digest(b"")}, paid=digest(paid), raw=digest(raw)))
        files = {home / "train_tape.json": tape, home / "train_paid.jsonl": paid,
                 home / "train_raw.jsonl": raw, home / "input.py": b""}
        inputs = measurement.Measurements(files.__getitem__)
        inputs.record(home / "train_tape.json", digest(tape))
        inputs.verify()
        args = home, "train", [(7, 0)], lambda s, i: [True]
        if good:
            assert inputs.paired_rows(*args) == [json.loads(raw)]
            files[home / "input.py"] = b"changed"
            with pytest.raises(ValueError, match="Evidence drift"):
                inputs.verify()
        else:
            with pytest.raises(ValueError):
                inputs.paired_rows(*args)


def test_commitment_failure_prevents_hidden_access(monkeypatch):
    opened = []
    original = measurement.Measurements.read

    def observe(self, path):
        opened.append(path.name)
        return original(self, path)

    monkeypatch.setattr(measurement.Measurements, "read", observe)
    monkeypatch.setattr(adaptive, "blind", lambda *_: ([], "invalid", b""))
    with pytest.raises(ValueError, match="Blind forecast"):
        adaptive.check()
    assert "test_paid.jsonl" in opened
    assert not any(name.endswith("_raw.jsonl") for name in opened)


def test_replay_matches_actions_and_preserves_the_negative_result():
    before, modules = list(sys.path), set(sys.modules)
    outputs = adaptive.check()
    assert sys.path == before
    assert not any("birth_of_a_compass" in k for k in set(sys.modules) - modules)
    assert not {"panels", "paired_views", "retention", "scorecard", "forget"} & (set(sys.modules) - modules)
    assert digest(outputs["results.json"]) == adaptive.REPORT
    assert len(outputs["actions.jsonl"].splitlines()) == 2560
    result = json.loads(outputs["results.json"])
    assert result["gates"] == dict(recovery=False, stability=True, timing=True)
    assert result["passed"] is False

"""FRAME: calibration. Regression tests for the isolated Rule Recall replay."""
from hashlib import sha256
import json
import sys

import pytest

from CAT_CAS._lib.compass_map import UNIT
from CAT_CAS._lib.compass_measurements import ADAPTIVE, RECALL, Measurements, disk
from CAT_CAS._lib.compass_recall import Archive, METHODS
from CAT_CAS._lib.compass_recall_panels import observation, recall_row, schedule
from CAT_CAS._lib.compass_replay import journal
from CAT_CAS.tools import replay_rule_recall as replay


def test_rule_thresholds_and_dormant_independence():
    archive = Archive()

    def update(mass, weight=UNIT):
        post = [0] * 112
        post[42], post[-1] = mass, 100 - mass
        archive.observe(post, 0, weight, (), 0, 0)

    for value in (90, 90, 89, 90, 90):
        update(value)
    assert archive.rule == -1
    update(90)
    assert archive.rule == 42
    for value in (20, 20, 21, 20, 20, 20):
        update(value, UNIT // 2 + 1)
    assert archive.hits == -1
    update(20, UNIT // 2)
    assert archive.hits == archive.swapped == 0
    words = [0] * 96
    words[42] = 1
    for _ in range(5):
        archive.observe(None, None, None, words, 0, 1)
    assert (archive.rule, archive.hits, archive.swapped) == (42, 5, 0)
    archive.observe(None, None, None, words, 0, 0)
    assert (archive.hits, archive.swapped) == (0, 1)


def test_regenerated_fork_matches_record_and_alias_preserves_paid_site():
    s = 1303
    assert schedule(s)["fork"] == 63
    raw = disk(RECALL / "records.jsonl").splitlines()
    paid = disk(RECALL / "observations.jsonl").splitlines()
    for i in (0, 41, 62, 63, 68, 95):
        k = 3 * 96 + i
        zero = json.loads(raw[k])["zero"]
        row = recall_row(s, i, None, zero, [256 - n for n in zero])
        assert journal([row]).splitlines() == [raw[k]]
        assert journal([observation(row)]).splitlines() == [paid[k]]
        if i >= 63:
            mask = row["faces"][0] ^ row["faces"][3]
            assert mask.bit_count() == 8 and (mask >> row["q"] & 1) == 0
            row["faces"][3] ^= 1 << row["q"]
            with pytest.raises(ValueError, match="coupling"):
                observation(row)


def test_new_answer_cannot_change_current_or_earlier_forecasts():
    model = json.loads(disk(ADAPTIVE / "policy.json"))
    rows = list(map(json.loads, disk(RECALL / "observations.jsonl").splitlines()[288:384]))

    def predict():
        return replay.blind(journal(rows), model["table"], [1303])[0]

    before = predict()
    assert before[68 - 16][0].active("recall")
    rows[67][2] = [1 - bit for bit in rows[67][2]]
    after = predict()
    assert after[:68 - 16] == before[:68 - 16]
    assert not after[68 - 16][0].active("recall")
    with pytest.raises(ValueError, match="number"):
        replay.blind(journal(rows[:-1]), model["table"], [1303])


@pytest.mark.parametrize("failure", ["paid", "commitment", "actions"])
def test_failed_blind_checks_never_read_evaluator_inputs(monkeypatch, failure):
    opened = []

    def read(path):
        opened.append(path)
        assert path not in {RECALL / f for f in ("records.jsonl", "results.json", "tape.json")}
        raw = disk(path)
        return raw + b" " if failure == "paid" and path.name == "observations.jsonl" else raw

    if failure != "paid":
        expected = json.loads(disk(RECALL / "blind.json"))
        digest = "invalid" if failure == "commitment" else expected["commitment"]
        monkeypatch.setattr(replay, "blind", lambda *args: ([None] * 5120, digest, b"invalid"))
    with pytest.raises(ValueError, match={"paid": "Evidence drift", "commitment": "commitment",
                                          "actions": "Replay differs"}[failure]):
        replay.check(Measurements(read))
    assert RECALL / "observations.jsonl" in opened


def test_all_predictions_and_final_report_match_without_experiment_imports():
    modules, search = set(sys.modules), list(sys.path)
    inputs = Measurements()
    output = replay.check(inputs)
    assert sys.path == search
    loaded = set(sys.modules) - modules
    assert not any("birth_of_a_compass" in mod for mod in loaded)
    assert not loaded.intersection({"slot", "recall", "retention", "acquisition", "scores", "blind"})
    assert len(inputs.pins) == 90
    assert sha256(output["results.json"]).hexdigest() == replay.REPORT
    assert len(output["actions.jsonl"].splitlines()) * 4 * len(METHODS) == 143360
    report = json.loads(output["results.json"])
    assert report["passed"] and report["counts"]["strict"] == 58
    assert report["ever"]["shuffle"]["recall"] == 42
    assert report["summary"]["shuffle"]["uses"]["recall"] == 90
    assert report["streams"][3]["event"]["left"] == [29, 42, 94]

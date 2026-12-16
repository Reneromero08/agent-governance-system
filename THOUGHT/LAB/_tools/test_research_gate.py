"""Synthetic Lab gate regressions. No Git writes or experiment launches."""
import json
import re

import pytest

from _tools import research_gate as gate
from CAT_CAS.tools import lab_gate


KEY = "forecast/001"
PREFIX = gate.REGISTRY + "/" + KEY
PLAN = PREFIX + ".plan.json"
RESULT = PREFIX + ".result.json"
DATA = "weather/forecast/pairs.json"


def encode(obj):
    return json.dumps(obj, sort_keys=True).encode()


def example():
    plan = dict(scope="weather/forecast", objective="Reduce held-out forecast error",
                metric="absolute degrees", direction="min", mechanism="temporal filtering",
                baseline="seasonal mean", baseline_reason="best simple validation model",
                prediction="time order improves predictions", falsifier="order is irrelevant",
                intervention="reverse history", negative_control="shuffle unrelated IDs",
                uncertainty_method="exact error on a finite test set",
                min_effect=1, min_signal=0.5, max_noise=0.1, trial_limit=4,
                caps={"seconds": 20, "extra sensors": 0}, holdouts=["coast", "hills"])
    rows = {case: dict(candidate=dict(value=2, costs={"seconds": 19, "extra sensors": 0}),
                       baseline=dict(value=3, costs={"seconds": 1, "extra sensors": 0}),
                       valid=True, uncertainty=0, signal=0.6, noise=0.05) for case in plan["holdouts"]}
    return plan, dict(plan_sha256=gate.digest(encode(plan)), trials=["a", "b", "c", "d"], rows=rows)


def fixture():
    plan, pairs = example()
    data = encode(pairs)
    result = dict(evidence=DATA, sha256=gate.digest(data), replay="python replay.py",
                  limits="two weather stations")
    return {PLAN: encode(plan), RESULT: encode(result)}, {PLAN: encode(plan)}, {DATA: data}


def test_matched():
    records, frozen, files = fixture()
    latest = gate.evaluate(records, frozen, files.__getitem__)
    gate.check_claim("weather/forecast/REPORT.md", "Research-Gate: forecast/001\nbeats baseline", "", latest)
    gate.check_claim("_refactor/handoffs/X.md", f"Research-Gate: {KEY}\n{RESULT}", "", latest)
    gate.check_claim("weather/forecast/result.json", '{"research_gate":"forecast/001"}', "", latest)
    with pytest.raises(ValueError, match="not an open"):
        gate.before(KEY, latest, frozen)
    plan, evidence = example()
    plan["direction"] = "max"
    assert gate.score(plan, evidence)
    for row in evidence["rows"].values():
        row["candidate"]["value"] = 4
    assert not gate.score(plan, evidence)


@pytest.mark.parametrize("fault", ["external", "dead", "sham", "incorrect", "resource", "budget", "noise"])
def test_one_bad_stratum_stops_even_if_others_excel(fault):
    plan, evidence = example()
    evidence["rows"]["coast"]["baseline"]["value"] = 1000
    row = evidence["rows"]["hills"]
    if fault == "external":
        row["candidate"]["value"] = 3
    elif fault == "dead":
        row["signal"] = 0
    elif fault == "sham":
        row["noise"] = row["signal"]
    elif fault == "incorrect":
        row["valid"] = False
    elif fault == "resource":
        row["baseline"]["costs"]["extra sensors"] = 1
    elif fault == "noise":
        row["uncertainty"] = 0.01
    else:
        evidence["trials"].append("e")
    assert gate.score(plan, evidence)


def test_recursive_calibration_and_synthetic_internal_gain():
    plan, evidence = example()
    plan["holdouts"] = ["cover-6", "runs-6"]
    evidence["rows"] = dict(zip(plan["holdouts"], evidence["rows"].values()))
    for row, direct, table in zip(evidence["rows"].values(), (141.0, 134.3), (517.6, 555.6)):
        row["baseline"]["value"] = direct
        row["candidate"]["value"] = table
    assert len(gate.score(plan, evidence)) == 2
    evidence["internal_speedup"] = 100
    with pytest.raises(ValueError):
        gate.score(plan, evidence)


@pytest.mark.parametrize("fault", ["missing", "extra", "cost", "nan", "bool", "negative", "string"])
def test_incomplete_or_invalid_measurements_fail_closed(fault):
    plan, evidence = example()
    rows = evidence["rows"]
    arm = rows["hills"]["baseline"]
    if fault == "missing":
        rows.pop("coast")
    elif fault == "extra":
        rows["extra"] = rows["hills"]
    elif fault == "cost":
        arm["costs"].pop("seconds")
    elif fault == "negative":
        arm["costs"]["seconds"] = -1
    else:
        arm["value"] = {"nan": float("nan"), "bool": True, "string": "3"}[fault]
    with pytest.raises(ValueError):
        gate.score(plan, evidence)


@pytest.mark.parametrize("fault", ["same-commit", "removed", "edited", "digest", "rebound", "escape",
                                    "bad-id", "overlap", "duplicate"])
def test_freeze(fault):
    records, frozen, files = fixture()
    if fault == "same-commit":
        frozen.clear()
    elif fault == "edited":
        records[PLAN] += b" "
    elif fault == "removed":
        records.clear()
    elif fault == "digest":
        files[DATA] += b" "
    elif fault == "rebound":
        files[DATA] = encode(dict(gate.decode(files[DATA]), plan_sha256="wrong"))
        records[RESULT] = encode(dict(gate.decode(records[RESULT]), sha256=gate.digest(files[DATA])))
    elif fault == "escape":
        records[RESULT] = encode(dict(gate.decode(records[RESULT]), evidence="../escape"))
    elif fault == "bad-id":
        records[PLAN.replace("001", "01")] = records[PLAN]
    elif fault == "overlap":
        records[PLAN.replace("forecast", "other")] = records[PLAN]
    else:
        records[RESULT] = b'{"x":0,"x":1}'
    with pytest.raises(ValueError):
        gate.evaluate(records, frozen, files.__getitem__)


def test_stopped_successor():
    records, frozen, files = fixture()
    plan = gate.decode(records[PLAN])
    records.pop(RESULT)
    records[PREFIX + ".stop.json"] = encode(dict(reason="dead signal", evidence="replay failed"))
    frozen = dict(records)
    latest = gate.evaluate(records, frozen, files.__getitem__)
    with pytest.raises(ValueError):
        gate.check_claim(DATA, "Research-Gate: " + KEY, "", latest)
    successor = PLAN.replace("001", "002")
    plan.update(replaces=KEY, change="exploit spatial correlation")
    for field, value, reason in [("holdouts", ["desert"], "reused holdout"),
                                 ("mechanism", "spatial", "pivot"),
                                 ("prediction", "neighbors predict outliers", "prediction")]:
        records[successor] = encode(plan)
        with pytest.raises(ValueError, match=reason):
            gate.evaluate(records, frozen, files.__getitem__)
        plan[field] = value
    records[successor] = encode(plan)
    latest = gate.evaluate(records, frozen, files.__getitem__)
    with pytest.raises(ValueError, match="freeze"):
        gate.before("forecast/002", latest, frozen)
    gate.before("forecast/002", latest, records)


@pytest.mark.parametrize("text", [
    "100x faster", "Outperforms the previous method", "accuracy improved by 15%",
    '{"speedup": 7}', '{"research_gate":"other/001"}', "Research-Gate: forecast/001",
    "Research-Gate: diagnostic a descriptive pilot\nbeats baseline", "STOP_LOCAL_TUNING\ncontinue tuning",
    "Research-Gate: diagnostic pilot\nResearch-Gate: diagnostic again",
    "STOP_LOCAL_TUNING\n100x faster",
])
def test_unbound_claim(text):
    with pytest.raises(ValueError):
        gate.check_claim("other/deep/untitled", text, "", {})


def test_ordinary_work():
    for text in ["Proved the rank bound.", "Corrected a path.", "No meaningful difference.",
                 "Research-Gate: diagnostic internal pilot only\n100x faster locally"]:
        gate.check_claim("notes.md", text, "", {})
    gate.check_claim("notes.md", "2x faster\ncitation", "2x faster", {})
    with pytest.raises(ValueError):
        gate.check_claim("notes.md", "citation", "Research-Gate: forecast/001", {})


def test_nested_scope_and_relabelled_stop():
    records, frozen, files = fixture()
    records.pop(RESULT)
    records[PREFIX + ".stop.json"] = encode(dict(reason="control failed", evidence="run 2"))
    plan = gate.decode(records[PLAN])
    another = PLAN.replace("forecast", "improved")
    for path, reason in [("weather/forecast/new", "overlaps"), ("other/scope", "repeats stopped")]:
        records[another] = encode(dict(plan, scope=path))
        with pytest.raises(ValueError, match=reason):
            gate.evaluate(records, frozen, files.__getitem__)


def test_source_binding_and_markdown_examples():
    with pytest.raises(ValueError, match="no current eligible"):
        gate.check_claim("solver.py", "# Research-Gate: forecast/001", "", {}, prose=False)
    gate.check_claim("guide.md", 'Example of JSON\n{"research_gate": "forecast/001"}', "", {})


def test_duplicate_trials():
    plan, evidence = example()
    evidence["trials"] = ["x", "X"]
    with pytest.raises(ValueError, match="unique trial"):
        gate.score(plan, evidence)


def test_guide_is_replayable():
    doc = (gate.LAB / "_tools/RESEARCH_GATE.md").read_text()
    gate.check_claim("_tools/RESEARCH_GATE.md", doc, "", {})
    plan, pairs, result = re.findall(r"```json\n(.*?)\n```", doc, re.S)
    plan = plan.encode()
    pairs = pairs.replace("REPLACE_WITH_PLAN_DIGEST", gate.digest(plan)).encode()
    result = result.replace("REPLACE_WITH_PAIRS_DIGEST", gate.digest(pairs)).encode()
    latest = gate.evaluate({PLAN: plan, RESULT: result}, {PLAN: plan}, {DATA: pairs}.__getitem__)
    assert latest["forecast"][1] == gate.REVIEW


def test_losing_evidence_can_be_recorded_but_not_promoted():
    records, frozen, files = fixture()
    evidence = gate.decode(files[DATA])
    evidence["rows"]["hills"]["noise"] = 0.6
    files[DATA] = encode(evidence)
    records[RESULT] = encode(dict(gate.decode(records[RESULT]), sha256=gate.digest(files[DATA])))
    latest = gate.evaluate(records, frozen, files.__getitem__)
    assert latest["forecast"][1] == gate.STOP
    gate.check_claim(DATA, "Research-Gate: diagnostic sham reached same score\nNo speedup.", "", latest)
    with pytest.raises(ValueError, match="no current eligible"):
        gate.check_claim(DATA, "Research-Gate: " + KEY, "", latest)


def test_wrong_report_or_missing_board_link():
    records, frozen, files = fixture()
    latest = gate.evaluate(records, frozen, files.__getitem__)
    for path in ["elsewhere/REPORT.md", "_refactor/handoffs/X.md"]:
        with pytest.raises(ValueError):
            gate.check_claim(path, "Research-Gate: " + KEY, "", latest)


def test_staged_board_cannot_skip_gate(monkeypatch):
    calls = []
    monkeypatch.setattr(lab_gate.sys, "argv", ["lab_gate.py", "--changed"])
    monkeypatch.setattr(lab_gate, "frontier_check", lambda: True)
    monkeypatch.setattr(lab_gate, "staged_names", lambda: {"THOUGHT/LAB/_refactor/handoffs/X.md"})

    def fail(name, cmd, **kwargs):
        calls.append((name, cmd[-2:], kwargs["cwd"]))
        return False

    monkeypatch.setattr(lab_gate, "run", fail)
    assert lab_gate.main() == 1
    assert calls == [("research_gate", ["_tools.research_gate", "--staged"], gate.LAB)]

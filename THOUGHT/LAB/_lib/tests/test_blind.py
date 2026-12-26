"""Blind evaluation controls and saved-study replay checks."""
import pytest

from _lib.experiments.blind import grouping, grouped_heldout, heldout
from _tools import blind_replay as replay
from _tools.lab_drift import git


def test_pairs_ignore_label_names_and_count_both_errors():
    truth = {1: "a", 2: "a", 3: "b", 4: "b", 5: "c"}
    expected = dict(items=5, correct=1, missed=1, extra=2, separated=6, precision=1/3, recall=0.5)
    assert grouping(truth, [[3, 1, 2], [4], [5]]) == expected
    assert grouping(truth, [[4], [5], [2, 1, 3]]) == expected
    assert grouping({1: 7}, [[1]])["precision"] is None
    assert grouping({1: 1, 2: 2}, [[1, 2]])["recall"] is None


@pytest.mark.parametrize("groups", [[[1]], [[1], [2], []], [[1, 2], [1]], [[1], [3]], [[True, 2]]])
def test_incomplete_or_aliased_groups(groups):
    with pytest.raises(ValueError):
        grouping({1: "a", 2: "b"}, groups)


def compare(other, training=(9,)):
    return heldout(training_ids=training, actual=[(1, 0), (2, 1)],
                   predictions={"base": other, "test": [(1, 0), (2, 0)]}, candidate="test")


def test_tie_cannot_hide_a_regression():
    result = compare([(1, 1), (2, 1)])
    assert result["exact"] == {"test": 1, "base": 1}
    assert result["paired"]["base"] == dict(repaired=1, regressed=1, both=0, neither=0)
    with pytest.raises(ValueError, match="overlap"):
        compare([(1, 1), (2, 1)], training=(2,))


@pytest.mark.parametrize("other", [[], [(1, 1)], [(2, 1), (1, 1)], [(1, 1), (1, 1)],
                                   [(1, False), (2, 1)], [(1, 0.0), (2, 1)], [(1, float("nan")), (2, 1)]])
def test_streams_fail_closed(other):
    with pytest.raises(ValueError):
        compare(other)


def test_recount_all_saved_forecasts():
    head = git("rev-parse", "HEAD").decode().strip()
    rows = list(replay.links(head, replay.PINS))
    assert len(rows) == 8
    results = {r["name"]: r["result"] for r in rows}
    compass = results["Compass 103"]
    assert compass["groups"] == dict(correct=60, extra=0, missed=7)
    assert compass["forecasts"] == dict(repaired=685, regressed=325, both=3505, neither=1629)
    assert sorted(v["repaired"] - v["regressed"] for v in compass["panels"].values()) == [53, 80, 104, 123]
    releases = compass["releases"]
    assert releases["unit"] == "case" and releases["calibrated"] == releases["count"] == 12
    assert releases["outcomes"]["unshared"] == dict(wins=12, ties=0, losses=0)
    gains = [r["repaired"] - r["regressed"] for r in releases["unshared"]]
    assert (min(gains), max(gains), sum(gains)) == (18, 60, 360)
    assert all(names == ["sparse", "unshared"] for names in compass["panel_controls"].values())
    primon = results["Primon E19"]
    assert primon["groups"]["correct"] == 614
    assert primon["groups"]["extra"] == primon["groups"]["missed"] == 0
    assert primon["forecasts"] == 336 and primon["max_error"]["prediction"] < 1e-13
    with pytest.raises(ValueError, match="changed"):
        list(replay.links(head, {}))


def test_thirty_actions_can_be_five_group_ties():
    rows = list(enumerate(range(30)))
    scores = grouped_heldout(training=[(-1, "fit")], groups=[(k, k % 5) for k, _ in rows],
                             actual=rows, candidate="student",
                             predictions={"student": rows, "closure": rows, "control": rows})
    assert scores["count"] == 30 and scores["group_count"] == 5
    assert scores["best_exact_controls"] == ["closure", "control"]
    assert scores["group_outcomes"]["closure"] == dict(wins=0, ties=5, losses=0)
    assert all(group["paired"]["closure"]["both"] == 6 for group in scores["by_group"])


def grouped(**changes):
    params = dict(training=[(0, "train")], groups=[(1, "a"), (2, "a"), (3, "b")],
                  actual=[(1, 1), (2, 1), (3, 1)], candidate="test",
                  predictions={"test": [(1, 1), (2, 1), (3, 0)], "base": [(1, 0), (2, 0), (3, 1)]})
    return grouped_heldout(**{**params, **changes})


def test_case_holdout_exposes_calibration_and_pooled_gain_can_hide_a_loss():
    with pytest.raises(ValueError, match="groups overlap"):
        grouped(training=[(0, "b")])
    scores = grouped(training=[(0, "b")], unit="case")
    assert scores["training_overlap"] == ["b"]
    assert scores["exact"] == {"test": 2, "base": 1}
    assert scores["group_outcomes"]["base"] == dict(wins=1, ties=0, losses=1)
    assert scores["by_group"][1]["paired"]["base"]["regressed"] == 1


@pytest.mark.parametrize("kwargs", [
    dict(training=[(3, "train")], unit="case"), dict(training=[(0, "c"), (0, "d")]),
    dict(unit="trial"), dict(groups=[(1, "a"), (2, "a")]),
    dict(groups=[(1, "a"), (1, "a"), (3, "b")]), dict(groups=[(2, "b"), (1, "b"), (3, "a")]),
    dict(groups=[(1, True), (2, "a"), (3, "b")]), dict(training=["ab"]),
    dict(predictions={"test": [(3, 1), (1, 1), (2, 1)], "base": [(1, 1), (2, 1), (3, 1)]}),
])
def test_group_assignments_and_streams_fail_closed(kwargs):
    with pytest.raises(ValueError):
        grouped(**kwargs)

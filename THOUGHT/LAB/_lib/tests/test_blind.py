"""Blind evaluation controls and saved-study replay checks."""
import pytest

from _lib.experiments.blind import grouping, heldout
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
    primon = results["Primon E19"]
    assert primon["groups"]["correct"] == 614
    assert primon["groups"]["extra"] == primon["groups"]["missed"] == 0
    assert primon["forecasts"] == 336 and primon["max_error"]["prediction"] < 1e-13
    with pytest.raises(ValueError, match="changed"):
        list(replay.links(head, {}))

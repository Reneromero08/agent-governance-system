import math
import pytest

from _lib.experiments.decisions import evaluate


def study():
    return dict(axes={"site": ([(10, "a")], [(1, "a"), (2, "b")]),
                      "type": ([(10, "z")], [(1, "x"), (2, "x")])},
                regrets={"new": [(1, .02), (2, 0)], "old": [(1, .03), (2, 0)],
                         "a": [(1, 1), (2, .1)], "b": [(1, .2), (2, 1)]},
                candidate="new", initial="old", erasures=("a", "b"),
                thresholds={"optimal": 0, "close": .02}, unit="case")


def test_two_axes_threshold_equality_and_intersection_of_corrections():
    result = evaluate(**study())
    a = result["panels"]["site"]
    assert a["close"]["training_overlap"] == ["a"]
    assert a["optimal"]["exact"]["new"] == 1
    assert a["close"]["exact"]["new"] == 2
    assert a["close"]["paired"]["old"]["repaired"] == 1
    assert result["panels"]["type"]["close"]["group_count"] == 1
    assert result["corrections"]["close"]["joint"] == [1]
    assert result["corrections"]["optimal"]["joint"] == []


@pytest.mark.parametrize("bad", [-1, True, math.inf, math.nan, "0"])
def test_invalid_regrets_and_tolerances(bad):
    example = study()
    example["regrets"]["new"][0] = (1, bad)
    with pytest.raises(ValueError):
        evaluate(**example)
    with pytest.raises(ValueError):
        evaluate(**dict(study(), thresholds={"t": bad}))


def test_refuse_training_leakage_inconsistent_panels_and_erasure_aliases():
    for change in (dict(unit="group"), dict(erasures=["old"]), dict(erasures=["a", "a"]), dict(axes={})):
        with pytest.raises(ValueError):
            evaluate(**dict(study(), **change))
    for index in range(2):
        example = study()
        example["axes"]["type"][index][0] = (11, "x")
        with pytest.raises(ValueError):
            evaluate(**example)
    example = study()
    example["regrets"]["old"].reverse()
    with pytest.raises(ValueError):
        evaluate(**example)

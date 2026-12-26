"""Synthetic paired measurements with independent controls and per-arm costs."""
from copy import deepcopy

import pytest

from _lib.experiments import paired
from _tools.test_research_gate import example, encode


def build(plan, evidence, *, pairs=None):
    return paired.build(encode(plan), plan_sha256=evidence["plan_sha256"],
                        trials=evidence["trials"],
                        observations=evidence["rows"].items() if pairs is None else pairs)


def test_digest_order_ledger_and_immutability():
    plan, data = example()
    result, reasons = build(plan, data)
    assert result == data and not reasons
    data["rows"]["coast"]["baseline"]["costs"]["seconds"] = 21
    assert result != data
    assert build(plan, data)[1] == ["coast baseline over seconds"]
    items = list(data["rows"].items())
    for bad in [items[:1], items[::-1], items * 2]:
        with pytest.raises(ValueError, match="order"):
            build(plan, data, pairs=bad)
    with pytest.raises(ValueError, match="bytes"):
        build(dict(plan, prediction="after the trial"), data)


@pytest.mark.parametrize("direction,expected", [("max", -1), ("min", 1)])
def test_strata_are_never_pooled(direction, expected):
    plan, data = example()
    row = data["rows"]["coast"]
    row.update(uncertainty=0.25, signal=0, noise=1, valid=False)
    row["candidate"]["costs"]["seconds"] = 22
    data["trials"].append("failed attempt")
    rows, reasons = paired.assess(dict(plan, direction=direction), data)
    assert rows["coast"]["gain"] == expected
    assert rows["coast"]["adjusted"] == expected - 0.25
    assert rows["coast"]["costs"]["candidate"]["seconds"] == 22
    assert reasons[:6] == ["trial budget", "coast candidate over seconds", "coast failed correctness",
                           "coast weak intervention", "coast negative control", "coast external effect too small"]
    assert len(reasons) == (6 if direction == "min" else 7)


def test_bad_measurements_never_report_a_gain():
    plan, data = example()
    for field, value in [("uncertainty", -1), ("noise", float("nan")), ("signal", True),
                         ("valid", 1), ("baseline", {"value": 1, "costs": {}})]:
        bad = deepcopy(data)
        bad["rows"]["coast"][field] = value
        with pytest.raises(ValueError):
            build(plan, bad)
    data["trials"].append("A")
    with pytest.raises(ValueError, match="unique"):
        build(plan, data)

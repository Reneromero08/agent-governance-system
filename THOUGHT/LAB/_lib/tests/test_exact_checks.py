import pytest

from FORMALGEN.formalgen.pipeline import run_numerical_test
from _lib.experiments import checked_bytes, decode
from _lib.verification.formalgen import exact_checks
from _tools.adapter_links import COMPASS
from _tools.lab_inventory import LAB


@pytest.mark.parametrize("values,expected", [
    ({}, {}), ({"a": 1}, {}), ({}, {"a": 1}), ({"a": 1}, {"b": 1}),
    ({"": 1}, {"": 1}), ({"x": 1}, {"x": True}), ({"x": False}, {"x": 0}),
    ({"x": float("nan")}, {"x": 0}), ({"x": 0}, {"x": float("inf")}),
])
def test_malformed_inputs(values, expected):
    with pytest.raises(ValueError):
        exact_checks(values, expected)


def test_frozen_measurements_and_exact_integer_mismatch():
    measured = dict(x=2**53 + 1, y=0)
    predicted = dict(y=0, x=2**53)
    tests = exact_checks(measured, predicted)
    measured.clear()
    predicted.clear()
    assert [test.test_id for test in tests] == ["y", "x"]
    passed, failed = map(run_numerical_test, tests)
    assert passed["passed"] is True
    assert failed["passed"] is False and failed["error"] is None
    assert failed["rel_tol"] == 0 and failed["actual"] == 2**53 + 1


@pytest.mark.parametrize("label,pin,count", [
    ("span", "325668b28ab67227adeb555faeef1ee25905d7df7e7405b8be9fa6241a12e041", 5),
    ("separates", "6159144903432169d8680f2a55320a2e9d18ff2fc2d446a3c787af673b7e2cb0", 18),
])
def test_reconstruct_every_declared_result_from_saved_metrics(label, pin, count):
    path = LAB / COMPASS / "studies/inquiry/active_inquiry" / f"evidence_{label}.json"
    evidence = decode(checked_bytes(path, pin))
    rows = evidence["formalgen_certification"]["numerical_results"]
    expected = {r["test_id"]: r["predicted"] for r in rows}
    assert len(rows) == len(expected) == count
    measured = {name: evidence["metrics"][name] for name in expected}
    if label == "separates":
        with pytest.raises(ValueError):
            exact_checks(evidence["metrics"], expected)
    specs = exact_checks(measured, expected)
    assert [run_numerical_test(spec) for spec in specs] == rows

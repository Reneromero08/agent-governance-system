import pytest

from _lib.numerics.behavior import capture, differences, intervention, require_restart


def test_exact_snapshot_is_immutable_and_restart_is_order_bound():
    sample = {"bits": [1, 2], "seed": 7}
    rows = [("first", sample, [2.0]), ("second", None, False)]
    original = capture(rows)
    key = original.digest()
    assert require_restart(key, [("first", {"seed": 7, "bits": [1, 2]}, [2.0]), rows[1]]) == original
    for modified in (rows[::-1], rows[:-1], [rows[0], ("second", None, 0)],
                     [("first", sample, [2]), rows[1]]):
        with pytest.raises(ValueError):
            require_restart(key, modified)
    sample["bits"].reverse()
    assert original.digest() == key
    with pytest.raises(ValueError, match="Probe"):
        differences(original, capture(rows))


@pytest.mark.parametrize("bad", [[], [("a", 1, 2)] * 2, [("", 1, 2)], [("a", float("nan"), 0)],
                                [("a", 1, [float("inf")])], [("a", {1: "key"}, 2)], [("a", 1, (1,))]])
def test_malformed_cases_are_rejected(bad):
    with pytest.raises(ValueError):
        capture(bad)


def test_equal_totals_do_not_hide_regressions_or_a_changed_control():
    def panel(outputs):
        return capture((name, {"setting": name}, output)
                       for name, output in zip("ABCD", outputs, strict=True))

    reference = panel([0, 0, 0, 0])
    before = panel([1, 0, 2, 2])
    after = panel([0, 1, 1, 2])
    assert intervention(reference, before, after, sham=before) == dict(
        repaired=("A",), regressed=("B",), changed_wrong=("C",), still_wrong=("C", "D"))
    with pytest.raises(ValueError, match="control"):
        intervention(reference, before, after, sham=after)

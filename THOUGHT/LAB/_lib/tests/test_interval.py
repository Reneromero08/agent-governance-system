from fractions import Fraction
import math
import sys

import pytest

from _lib.verification.interval import certify_interval


def test_graph_boundary_requires_verified_inputs(monkeypatch):
    from _tools import interval_replay as replay
    from _tools.lab_inventory import LAB
    from hashlib import sha256
    data = {p: (LAB / p).read_bytes() for p in replay.PINS}
    assert {p: sha256(v).hexdigest() for p, v in data.items()} == replay.PINS
    monkeypatch.setattr("_tools.indexed_inputs.stream", lambda *a, **k: data.items())
    row, = replay.links("head", replay.PINS)
    assert row["line"] == 1185 and not row["result"]["latent_law_certified"]
    with pytest.raises(ValueError):
        list(replay.links("head", {}))


def test_rounded_boundary_cannot_turn_compatibility_into_a_proof():
    e = 2.0 ** -54
    assert 1.0 + e == 1.0
    for y in (-1., 1.):
        result = certify_interval(y, 1., e)
        assert result["decision"] == "ABSTAIN_COMPATIBLE_UNCERTIFIED"
        lo, hi = result["latent_abs_x_interval"]
        assert lo < 1.0 < hi
        assert result["measured_compatible"] and not result["latent_law_certified"]
        assert not result["source_uniqueness_certified"]


@pytest.mark.parametrize("invalid", [True, None, "1", math.nan, math.inf, -math.inf])
def test_invalid_input_fails_closed(invalid):
    for i in range(3):
        args = [1., 2., 0.]
        args[i] = invalid
        with pytest.raises(ValueError):
            certify_interval(*args)


def test_exact_classification_and_enclosure():
    for y in (0, 1, -2, 2**54 + 1, Fraction(1, 3), 5e-324):
        for t in (0, 1, 2, 2**54):
            for e in (0, 1, 2, Fraction(1, 7), 2.**-54):
                r = certify_interval(y, t, e)
                lo, hi = r["latent_abs_x_interval"]
                a, b = abs(Fraction(y)), Fraction(e)
                assert lo <= max(0, a - b) <= a + b <= hi
                assert r["latent_law_certified"] == (a <= t - b)
                assert r["latent_contradiction_certified"] == (a > t + b)
                assert r["measured_compatible"] == (a <= t + b)
    assert certify_interval(3, 2, 1)["decision"].startswith("ABSTAIN")
    assert certify_interval(3, 4, 1)["decision"] == "CERTIFY_LAW"
    assert certify_interval(-3, 1, 1)["decision"] == "REJECT_CONTRADICTION"
    for args in [(1, -1, 1), (1, 1, -1)]:
        with pytest.raises(ValueError):
            certify_interval(*args)
    with pytest.raises(OverflowError):
        certify_interval(sys.float_info.max, 1, sys.float_info.max)

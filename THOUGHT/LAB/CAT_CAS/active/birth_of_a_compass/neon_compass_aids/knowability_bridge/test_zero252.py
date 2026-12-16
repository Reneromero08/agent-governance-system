"""Independent exact arithmetic checks for the two legal noise vectors."""
from fractions import Fraction as F
import json
from math import isqrt

from grade_zero252 import LIMIT, distances, family_bound, span
from zero252 import HERE, NOISE, SHIFT, U, encoded, freeze, stencil, study


def independent_pair(p, tape, params):
    a, u, b, v, f, g = params

    def apply(row, bias=0):
        # Subtract the first sample explicitly after perturbation.
        return F(sum(i * (x - tape[0]) for i, x in zip(row, tape, strict=True))
                 + U * bias, 10**27)

    S, Q, H, G = apply(a, u), apply(b, v), apply(f), apply(g)
    square = 2 * Q - S * S
    if square <= 0:
        return None
    k = isqrt(int(square * U * U))
    assert F(k*k, U*U) <= square < F((k+1)**2, U*U)
    c, s = study.transfer252.angle((2, 1), 64)
    d, t = study.transfer252.angle(study.PRIMES_EXT[p], 64)
    return [round((U * (G + c*S*H) / d + sign * k*H*s/t) / 2) for sign in (1, -1)]


def test_disturbances_and_gain_cancellation():
    arms, tapes, frozen = freeze()
    assert encoded(frozen) == (HERE / "zero252_frozen.json").read_bytes()
    assert len(SHIFT) == 1535 and max(map(abs, SHIFT)) == NOISE == 9500000
    record = json.loads((HERE / "zero252_results.json").read_bytes())["results"]
    for name, rows in arms.items():
        for key, forecasts in frozen["forecast_ticks"][name].items():
            i, p = map(int, key.split("/"))
            for sign, pair in forecasts.items():
                tape = [x + int(sign)*delta + 123456789
                        for x, delta in zip(tapes[i], SHIFT, strict=True)]
                assert independent_pair(p, tape, stencil(rows, p)) == pair
            row = record[name][key]
            assert row["necessary_condition"]["excludes"]
            if name in ("original", "planck", "smooth"):
                assert row["0"]["verdict"] == "pass"
                assert row["-1"]["near"] > LIMIT and row["1"]["near"] > LIMIT
                assert span(forecasts["1"], forecasts["-1"]) > 4 * LIMIT
                assert row["necessary_condition"]["family_floor_ticks"] > 4 * LIMIT
            else:
                assert row["0"]["verdict"] in ("abstain", "miss")


def test_tolerance_and_abstention():
    box = [[0, 1], [0, 0]]
    assert distances([LIMIT, 0], box)["verdict"] == "pass"
    assert distances([LIMIT+1, 0], box)["verdict"] == "open"
    assert distances([LIMIT+2, 0], box)["verdict"] == "miss"
    assert distances(None, box)["verdict"] == "abstain"


def test_scope_limits():
    args = [4, F("3.2"), F(".00001"), F(".0062"), F(".01"), F(".30")]
    assert family_bound(*args) > 4 * LIMIT
    for i, x in enumerate([5, 3, F(".00002"), 0, F(".02"), F(".31")]):
        assert family_bound(*args[:i], x, *args[i+1:]) is None

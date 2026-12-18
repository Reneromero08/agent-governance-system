"""Exact degree-grid checks for TORUS_READOUT.md. No simulator needed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B torus_readout_test.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, prediction from a fixed-width readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase observation test only
"""
from fractions import Fraction
from itertools import product


def bit(angle):
    return int(angle % 360 < 180)


def forecast(start, seconds):
    a, b, c = start
    return (bit(a), bit(b), bit(c + 10 * seconds))


def test_pair():
    p, q = (270, 270, 200), (270, 270, 300)
    for tick in range(720):
        # Tenths of a second, including both sides of each wrap.
        t = Fraction(tick, 10)
        split = forecast(p, t) != forecast(q, t)
        assert split == (60 <= tick % 180 < 160)
    assert forecast(p, 10) == (0, 0, 0)
    assert forecast(q, 10) == (0, 0, 1)


def test_offsets():
    sufficient = []
    for offset in range(360):
        pairs = {(bit(x), bit(x + offset)) for x in range(360)}
        if len(pairs) == 2:
            sufficient.append(offset)
        else:
            assert len(pairs) == 4
    assert sufficient == [0, 180]


def test_control():
    for start in product((0, 90, 179, 180, 270, 359), repeat=3):
        a, b, c = forecast(start, 0)
        assert forecast(start, 18) == (a, b, 1 - c)
        assert forecast(start, 36) == (a, b, c)


if __name__ == "__main__":
    test_pair()
    test_offsets()
    test_control()
    print("PASS: 720 times, 129600 angle pairs, 216 control starts")

"""Choose a measurement before receiving either source.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: support, exponent, envelopes and two local laws in PLAN.md.
VERIFICATION INPUTS: none. No sample, coefficient table or character reaches design.
"""
from fractions import Fraction as Q
import cmath
import json
import math
from pathlib import Path
import sys

SIGMA = 13
KINDS = {"wave": 1, "gas": 2}


def phase(low, nuisance, target):
    """First positive half-turn of the nuisance relative to the low mode."""
    t = math.pi / math.log(nuisance / low)
    rotation = cmath.exp(1j * t * math.log(low))
    signed = -math.sin(t * math.log(target / low))
    return t, rotation, signed


def majorant(n):
    # Sum_{m>=n} m^(1-sigma), via the first term and decreasing integral.
    return Q(1, n**12) + Q(1, 11*n**11)


def design(kind):
    d = KINDS[kind]
    low, target = 2, 4
    nuisance, = range(low+1, target)
    t, _, signed = phase(low, nuisance, target)
    # 5/3 < log(2)/log(3/2) < 12/7. The remaining angle is in
    # (2*pi/7,pi/3), hence sin(angle) > .89-.89^3/6 > 3/4.
    x = Q(89, 100)
    if not (Q(3, 2)**5 < 2**3 and Q(3, 2)**12 > 2**7
            and x < Q(2, 7)*Q(314, 100) and x-x**3/6 > Q(3, 4)):
        raise ArithmeticError("angle bound")
    radius = Q(d, 2**27)
    tail_x = Q(4, 3**13) + majorant(4)
    tail_y = Q(2 if kind == "wave" else 5, 5**13) + majorant(6)
    ex = 2**13*(tail_x+radius)
    ey = 4**13*(tail_y+radius)*Q(4, 3)
    # If X did not decide, a base wave has |lambda| <= 1/8 + ex.
    slack = d - (Q(1, 8)+ex)**2 - ey
    ok = ex < Q(1, 32) and ey < Q(9*d, 10) and slack > 0 and signed > .75
    return dict(kind=kind, certified=ok, sigma=SIGMA, radius=str(radius),
                ordinate=t, signed=signed, low_error=str(ex), high_error=str(ey),
                sign_slack=str(slack), real_axis="abstain", twice_radius="abstain")


if __name__ == "__main__":
    data = [design(k) for k in KINDS]
    path = Path(__file__).with_name("forecast.json")
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(data, indent=2)+"\n")
    elif sys.argv[1:] != ["--check"] or data != json.loads(path.read_text()):
        raise ValueError("forecast mismatch")
    print([(v["kind"], v["certified"], float(Q(v["sign_slack"]))) for v in data])

"""Read a target-scaled four-word packet with no rival fields or weights.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: public forecast and fixed-point readings in declared units.
VERIFICATION INPUTS: none. The caller grades answers against the hidden support.
"""
from fractions import Fraction as Q

BITS = 48
SCALE = 1 << BITS


def read(plan, words):
    if len(words) != 4 or not all(type(w) is int for w in words):
        raise ValueError("expected four integer codes")
    a = Q(plan["slope"])
    r, u, y, v = (Q(w, SCALE) for w in words)
    first, second = y-r, v-u
    score = second-a*first
    error = (1+a)/SCALE
    if score < -error:
        verdict = "inconsistent"
    elif score > error:
        verdict = "foreign"
    else:
        verdict = "unresolved"
    return dict(first=float(first), second=float(second),
                first_rejects=abs(first)*SCALE > 1,
                second_rejects=abs(second)*SCALE > 1,
                score=float(score), error=float(error), verdict=verdict,
                outside_mass_ceiling=float((score+error)/Q(plan["margin"]))
                if verdict != "inconsistent" else None)

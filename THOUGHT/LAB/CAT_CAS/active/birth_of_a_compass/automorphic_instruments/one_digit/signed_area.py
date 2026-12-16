"""One algebraic substitution per archived series. No probe selection or fitting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh signed_area.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 ask how one arithmetic symmetry carries two erased signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic follow-up to the same 76 odd Picard fits
OFF-FRAME: hypothetical access to coherent projections, no new band
"""
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = [(a,b) for a in range(2,24) for b in range(1,a) if a*a+b*b <= 23**2]
INPUT = [(4,2), (6,2), (8,4), (12,4), (5,1), (6,4)]
TARGET = [(3,1), (3,2)]
assert not set(INPUT).intersection(TARGET + [(2,1)])


def power_pair(u, v):
    # A hypothetical coherent sensor has two real components per reading.
    # Borrow and restore the two rational input words exactly.
    tape = list(u)
    raw = repr(tape).encode("ascii")
    def power(sign):
        for j in (0,1):
            tape[j] += sign*v[j]
        result = sum(z*z for z in tape)
        for j in (1,0):
            tape[j] -= sign*v[j]
        if repr(tape).encode("ascii") != raw:
            raise ValueError("Restoration")
        return result
    return power(1), power(-1)


def predict(six):
    a, b, c, d, e, f = six
    u, v, w = (b,-a), (c,d), (-e,-f)
    pairs = [power_pair(u, z) for z in (v,w)]
    # A componentwise magnitude sensor cannot tell w from -w.
    assert power_pair(u, (e,f)) == pairs[1][::-1]
    values, contrast = [], []
    for plus, minus in pairs:
        assert min(plus, minus) > 0
        values.append((plus-minus)/4)
        contrast.append(abs(plus-minus)/(plus+minus))
    assert values == [b*c-a*d, a*f-b*e]
    return b*b-a*c, values, contrast


def main():
    if not __debug__:
        raise ValueError("Enable assertions")
    rows = []
    for stem in ("first272", "trials271"):
        raw = (ROOT/(stem+".json")).read_bytes()
        print(stem, sha256(raw).hexdigest())
        packet = json.loads(raw)
        assert packet["radius"] == 23
        rows.extend(packet["rows"])
    assert [r["id"] for r in rows] == list(range(76))
    slot = [MODES.index(m) for m in INPUT]
    # Materialize every readout before grading. These are joint numerical
    # fits, so coordinate masking is not an independent data split.
    estimates = [predict([Q(r["coefficients"][j]) for j in slot]) for r in rows]
    errors = []
    for i, (r, (h, vals, contrasts)) in enumerate(zip(rows, estimates, strict=True)):
        c = r["coefficients"]
        assert len(c) == len(MODES) and Q(c[0]) == 1 and h > 0
        truth = [Q(c[MODES.index(m)]) for m in TARGET]
        assert all(x*y > 0 for x,y in zip(truth, vals, strict=True))
        # |log ||u+v|| - log ||u-v||| = atanh(contrast) >= contrast.
        assert min(contrasts) > Q(296,10000) > 2*Q(12,1000)
        errors.append([abs(h-1)] + [abs(z/h-t) for z,t in zip(vals, truth, strict=True)])
        if i in (24,62):
            print(i, "prediction", [float(z/h) for z in vals], "truth", list(map(float, truth)))
    worst = [max(xs) for xs in zip(*errors, strict=True)]
    assert max(worst) < Q(6,10**12)
    print("max errors for area, x and y", list(map(float, worst)))
    for j, target in enumerate(TARGET):
        q, i = min((v[j], i) for i, (_, _, v) in enumerate(estimates))
        print(target, "minimum contrast", float(q), "at", i)
    print("76/76 sign pairs. Four hypothetical log norms per row, exact input projections.")


if __name__ == "__main__":
    main()

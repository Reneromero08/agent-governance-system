"""OFF-FRAME. Read the rotor through the retained sign and independent native baseline.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from cmath import exp as cexp
import itertools
import json
from math import cos, exp, pi, sin, tau
from pathlib import Path
import sys
from bounds import bounds
from learn import score
from returns import TURN, propagate, spatial

HERE = Path(__file__).resolve().parent
EPS = 2.**-25
RULE = json.loads((HERE/"retained.json").read_text())
COEFFS = RULE["certified"][0]["coefficients"]
TIME = RULE["time"]


def estimate_signal(value):
    z = value*cexp(1j*TIME)
    return exp(2)*z.real, exp(8)*z.imag/RULE["signed"]


def pair(origin, opposite):
    return exp(2)*(origin-opposite)/2, exp(8)*(origin+opposite)/2


def fourier(process, a):
    total = 0j
    for n in range(1, 21):
        power = n*n if process == "diffusion" else (1-cos(n*TURN))/(1-cos(TURN))
        total += a**power*cexp(-(2+1j*TIME)*n*n)
    return total


def audit():
    rows, diffs, controls = [], [], []
    edges = [EPS*cexp(1j*tau*k/8) for k in range(8)]
    corners = list(itertools.product((-EPS, EPS), repeat=2))
    for i in range(5, 96):
        a = i/100
        for process, sign in [("diffusion", -1), ("jump", 1)]:
            space = spatial(process, a)
            value = propagate(space, TIME)
            diffs.append(abs(value-fourier(process, a)))
            controls.append(abs(propagate(space, pi/2) -
                                ((space[0]+space[4])-1j*(space[0]-space[4]))/2))
            complex_reads = [estimate_signal(value+e) for e in [0]+edges]
            native_reads = [pair(space[0]+x, space[4]+y) for x, y in [(0, 0)]+corners]
            for estimates in (complex_reads, native_reads):
                true_second = a**(4 if sign < 0 else (5-5**.5)/2)
                for x, y in estimates:
                    if not (abs(x-a) < .001 and abs(y-true_second) < .00011
                            and sign*score(COEFFS, x, y) > 0):
                        raise ArithmeticError((process, a, x, y))
            rows.append(dict(a=a, process=process, X=complex_reads[0][0], Y=complex_reads[0][1],
                             worst_complex=min(sign*score(COEFFS, *pt) for pt in complex_reads),
                             worst_pair=min(sign*score(COEFFS, *pt) for pt in native_reads)))
    if max(diffs+controls) >= 1e-12 or abs(TIME-pi/8) > 1e-15:
        raise ArithmeticError("independent comparison")
    # The jump walk visits exactly ten angles. At a -> 0 the Fourier
    # projection onto multiples of ten remains. Do not round it to zero.
    surviving = sum(cexp(-(2+1j*TIME)*(10*k)**2) for k in (1, 2))
    if not 0 < abs(surviving) < EPS:
        raise ArithmeticError("limiting control")
    return dict(summary=dict(cases=len(rows), disk_checks=len(rows)*len(edges),
                             corner_checks=len(rows)*len(corners), max_spatial_error=max(diffs),
                             max_quarter_error=max(controls), dc_removed_limit_gap=abs(surviving),
                             worst_complex=min(r["worst_complex"] for r in rows),
                             worst_pair=min(r["worst_pair"] for r in rows),
                             continuous=bounds()), rows=rows)


if __name__ == "__main__":
    data = audit()
    path = HERE/"results.json"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(data, indent=2)+"\n")
    elif sys.argv[1:] != ["--check"] or data != json.loads(path.read_text()):
        raise ValueError("transfer drift")
    print(data["summary"])

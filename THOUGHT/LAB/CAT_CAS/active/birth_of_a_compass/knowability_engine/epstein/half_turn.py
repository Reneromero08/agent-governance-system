"""Direct cross-check of a derived phase intervention, no frequency sweep.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from cmath import exp
from fractions import Fraction
from math import fsum, log, pi
from pathlib import Path
import json
import sys


def gas(a,b,c,normalizer,t,radius):
    # Independent direct 2D series. Never use the ratio law to generate data.
    s = complex(-2,-t)
    weights = [exp(s*log(a*x*x+b*x*y+c*y*y))
               for x in range(-radius,radius+1)
               for y in range(-radius,radius+1) if x or y]
    return complex(fsum(w.real for w in weights),
                   fsum(w.imag for w in weights))/normalizer


def verify():
    # The remaining square rings have 8k points and each norm is >= k^2.
    upper = sum(Fraction(1,4*(x*x+y*y)**2)
                for x in range(-6,7) for y in range(-6,7)
                if (x*x+y*y)%2) + Fraction(1,36)
    if upper >= Fraction(5,4):
        raise ArithmeticError(upper)
    radius = 128
    rows = []
    for j in range(3):
        t = j*pi/log(2)
        square = gas(1,0,1,4,t,radius)
        rect = gas(1,0,4,2,t,radius)
        target = gas(1,1,8,2,t,radius)
        rival = gas(1,0,31,2,t,radius)
        rows.append(dict(turns=j/2,t=round(t,12),
                         square_gap=round(abs(square-rect),12),
                         delayed_gap=round(abs(target-rival),12)))
    # Q_8 >= (x^2+y^2)/2, giving 8/R^2 for Q and 2/R^2 for D31.
    delta = 3/radius**2
    eta = 10/radius**2
    if not (rows[1]["square_gap"]-delta > rows[0]["square_gap"]+delta
            and rows[2]["square_gap"]+delta < rows[0]["square_gap"]-delta
            and rows[1]["delayed_gap"]+eta < rows[0]["delayed_gap"]-eta):
        raise ArithmeticError(rows)
    return dict(radius=radius,odd_upper=str(upper),square_tail=delta,
                delayed_tail=eta,observations=rows)


if __name__ == "__main__":
    path = Path(__file__).with_name("half_turn.json")
    out = verify()
    if sys.argv[1:]==["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(out,indent=2)+"\n")
    elif sys.argv[1:]!=["--check"] or json.loads(path.read_text())!=out:
        raise ValueError("phase replay mismatch")
    print(out)

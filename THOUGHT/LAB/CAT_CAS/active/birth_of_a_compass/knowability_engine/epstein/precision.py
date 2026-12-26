"""Rational enclosures of the gas gap at beta=2. See REPORT for the integral proof.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as F
from math import isqrt
import json
from pathlib import Path
import sys


def odd_sum_bounds(k):
    lo = sum(F(1,j**k) for j in range(1,256,2))
    return lo, lo+F(1,(k-1)*256**(k-1))


def arctan_bounds(q):
    # Alternating series for atan(1/q).
    lo = sum(F((-1)**j,(2*j+1)*q**(2*j+1)) for j in range(12))
    return lo, lo+F(1,25*q**25)


def bounds(c):
    if c < 2 or c%2:
        raise ValueError(c)
    # Machin: pi/4 = 4 atan(1/5) - atan(1/239).
    p,q = arctan_bounds(5)
    r,s = arctan_bounds(239)
    pi_lo,pi_hi = 16*p-4*s,16*q-4*r
    v = 10**16
    t = isqrt((4*c-1)*v*v)
    h_lo,h_hi = F(t,2*v), F(t+1,2*v)
    zlo,zhi = odd_sum_bounds(3)
    _,z5 = odd_sum_bounds(5)
    err = z5/h_lo**5
    lo = pi_lo*zlo/(2*h_hi**3)-err
    hi = pi_hi*zhi/(2*h_lo**3)+err
    if not 0 < lo < hi:
        raise ArithmeticError(c)
    scale = 10**14
    return dict(c=c, lower_units=int(lo*scale), upper_units=int(hi*scale)+1,
                unit="1e-14")


if __name__ == "__main__":
    rows = [bounds(c) for c in (2,4,6,8,16,32,64,128,256,512,1024,2048,4096,8192)]
    path = Path(__file__).with_name("precision.json")
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(rows,indent=2)+"\n")
    elif sys.argv[1:] != ["--check"] or json.loads(path.read_text()) != rows:
        raise ValueError("enclosure drift")
    print(rows[3],rows[-2])

"""Sum two independently counted class orbit families, including every shell to 64.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: the discriminant range and E2 index-two orbit generator.
VERIFICATION INPUTS: no readout, test label, or fitted parameter.
"""
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"companion"))
sys.path.insert(0, str(HERE.parents[1]/"neon_compass_aids/catos/v4/python"))
from derive import build
from arithmetic_lfunc_v42 import ppf

TOP = 64


def check(b, why):
    if not b:
        raise ArithmeticError(why)


def count(form):
    a, b, c = form
    check(0 <= b <= a <= c, form)
    # q >= a*(x^2+y^2)/2. Count one point from each sign pair.
    cap = math.isqrt(2*TOP)
    out = np.zeros((2, TOP+1), dtype=float)
    for y in range(cap+1):
        for x in range(-cap, cap+1):
            if y == 0 and x <= 0:
                continue
            n = a*x*x + b*x*y + c*y*y
            if n <= TOP:
                out[0, n] += 1
                # A retained direction is non-isotropic. The zero vector
                # mod 2 lies on the unique such direction as well.
                if n % 2 or (x % 2 == 0 and y % 2 == 0):
                    out[1, n] += 1
    return out


def sources(log):
    primes = [d for d in range(79, 500, 8)
              if all(d % p for p in range(2, math.isqrt(d)+1))]
    for d in [39]+primes:
        row = build((1+d)//4)
        m = len(row["forms"])
        meta = {"D": -d, "folded": m, "missing": len(row["missing"])}
        log.append(meta)
        if row["missing"]:
            continue
        t = np.array(row["operator"])
        h = 2*(m-1) + int(t[-1, -1])
        # Verify the complete folded cycle before projecting the character.
        def fold(j):
            return min(j % h, (-j) % h)
        expected = np.zeros_like(t)
        for j in range(m):
            for step in (-1, 1):
                expected[j, fold(j+step)] += 1
        check(np.array_equal(t, expected), "cycle")
        meta["class_number"] = h
        counts = np.stack([count(f) for f in row["forms"]])
        for k in range(1, 1+h//2):
            weights = np.zeros(m)
            for j in range(h):
                weights[fold(j)] += math.cos(math.tau*k*j/h)
            f, g = np.einsum("i,ijk->jk", weights, counts)
            yield -d, k, h, f, g


def sample(a, s):
    terms = ppf.log_derivative(a)
    wave = sum(a[n] * n**(-s) for n in range(1, TOP+1))
    gas = sum(v*n**(-s) for n, v in terms.items())/math.log(2)
    # Independently differentiate the direct finite sum. Its quotient
    # and the triangular series agree through TOP, not as polynomials.
    quotient = sum(a[n]*math.log2(n)*n**(-s) for n in range(2, TOP+1))/wave
    return dict(wave=complex(wave), gas=complex(gas)), float(abs(quotient-gas))

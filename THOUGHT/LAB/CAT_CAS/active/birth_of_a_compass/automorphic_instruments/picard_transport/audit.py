"""Post-prediction grade and alternate Euler coefficient computation.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, Hecke transport and infinite gas
OFF-FRAME: theory using supplied Hecke operators on a previously occupied window
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb
from pathlib import Path
import hashlib
import json
import sys

from flint import acb, arb, ctx
from transport import check, odd, partner, PRIMES, A, SCALE, phase, rectangle


def load(path,digest):
    raw = Path(path).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == digest, path)
    return json.loads(raw,parse_float=F)


def grade(data):
    archive = load("../picard_global300/even300.json",
                   "99585261d8164972d6a6d27b23fc5b21cd12ba63f57965c68afafc9cb9484e16")
    matches = [r for r in archive["rows"] if abs(r["r"]-F("64.45547594040859")) <= F(1,10**10)]
    check(len(matches)==1 and len(matches[0]["fits"])==2, "reference")
    def hit(pair,z):
        return pair[0] <= z*SCALE <= pair[1]
    scores = []
    for row in archive["rows"]:
        results = []
        for fit in row["fits"]:
            means = sum(hit(r["mean"],m) for r,m in zip(data["rows"],fit["means"],strict=True))
            products = sum(hit(data["products"][i][j],fit["K"][i][j])
                           for i in range(3) for j in range(i,3))
            results.append([means,products])
        scores.append(results)
    return dict(target=scores[archive["rows"].index(matches[0])],
                other_full=sum(z==[3,6] for row in scores for z in row)-sum(
                    z==[3,6] for z in scores[archive["rows"].index(matches[0])]),
                cases=len(scores))


def polynomial(t,k):
    return sum((-1)**j*comb(k-j,j)*t**(k-2*j) for j in range(k//2+1))


def recompute():
    # Use the cube scale, a closed polynomial instead of the recurrence,
    # one full quadrant, and simultaneous factorization at all six primes.
    W = odd()
    C = partner(W)
    d = (2+W(A**3)-3*C(A)**2).sqrt()
    totals = [acb(0) for _ in range(4)]
    count = 0
    for x in range(1,23):
        for y in range(23):
            if x*x+y*y>484:
                continue
            m = complex(x,y)
            cofactor = m
            terms = []
            for k,p in enumerate(PRIMES):
                for z in (p,p.conjugate()):
                    power = 0
                    while True:
                        q = complex(round((cofactor/z).real),round((cofactor/z).imag))
                        if q*z != cofactor:
                            break
                        cofactor = q
                        power += 1
                    if power:
                        terms.append((k,z,power))
            # Unaffected even coefficients cancel by reflection in this sum.
            unit = (phase(m,-4)-phase(m,4))/acb(0,2)
            base = d*W(cofactor)
            if terms:
                base += C(cofactor)
            for j in range(4):
                c = base
                for k,z,power in terms:
                    c *= polynomial(C(z)+(-1 if j==k+1 else 1)*d*W(z),power)
                totals[j] += c*unit
            count += 1
    return count,list(map(rectangle,totals))


def gap(a,b):
    return max(max(l-v,u-r) for (l,r),(u,v) in zip(a,b,strict=True))


def audit():
    ctx.prec,ctx.threads = 256,1
    data = load("transport.json","081096dd9aa6d723618bb61db0678344e2db60e04b961d7d7dd8f64513f70ab4")
    test = load("challenge.json","2157b9b00e1421e32e8e057acdd12e8a5c6751ee634324aa62951a0d5257c064")
    check(data["scale"] == test["scale"] == SCALE, "scale")
    worlds = test["enclosures"]
    count,alternate = recompute()
    # Subtract the uniform tail radius from both sides to compare prefixes.
    t = test["tail"]-1
    overlaps = [gap([[l+t,r-t] for l,r in world],other)<=0
                for world,other in zip(worlds,alternate,strict=True)]
    check(all(overlaps), "arithmetic reproduction")
    signed = worlds+[[[-r,-l] for l,r in w] for w in worlds]
    margins = [gap(a,b) for a,b in combinations(signed,2)]
    return dict(scale=SCALE,even=grade(data["local"]),terms=count,overlap=overlaps,
                compared=len(margins),separated=sum(m>0 for m in margins),
                minimum_coordinate_gap=min(margins))


if __name__ == "__main__":
    result = audit()
    if sys.argv[1:] == ["--check"]:
        check(result == json.loads(Path("audit.json").read_bytes()), "audit drift")
        print("comparison and alternate product expansion reproduced")
    else:
        check(len(sys.argv)==1, "usage [--check]")
        print(json.dumps(result,indent=1))

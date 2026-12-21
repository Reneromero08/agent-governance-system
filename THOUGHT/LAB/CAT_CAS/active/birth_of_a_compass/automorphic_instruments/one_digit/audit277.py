"""Independent arithmetic checks on retained outputs. No new fit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit277.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test a common pairing against independently fitted even modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived 76 levels only, no spectral search
OFF-FRAME: resolves numeric coordinates of a parity pair at a shared spectral parameter
"""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
from math import atan2, degrees, hypot
import json


def require(v):
    if not v:
        raise ValueError("control failure")


def counterexample():
    # Positive laws with equal moments of every monomial through degree 3.
    laws = ([(-1,F(1,2)),(1,F(1,2))],
            [(-F(3,2),F(2,9)),(0,F(5,9)),(F(3,2),F(2,9))])
    def mean(law,f):
        return sum(w*f(t) for t,w in law)
    def signature(t):
        t = F(t)
        return (F(1,8)+t/2,F(-1,4)-t/4,F(1,2)+t/8,F(1,3)+t/3)
    for k in range(4):
        for indices in product(range(4),repeat=k):
            def word(t):
                out = F(1)
                for i in indices:
                    out *= signature(t)[i]
                return out
            require(mean(laws[0],word)==mean(laws[1],word))
    defects = [mean(law,lambda t: ((signature(t)[0]-F(1,8))**2-F(1,4))**2)
               for law in laws]
    require(defects==[0,F(5,64)])
    print("85 ordered words through degree three agree. Quartic defects",*defects)


def main():
    counterexample()
    d = json.loads(Path("joint277.json").read_text())
    scores = json.loads(Path("score277.json").read_text())
    norms = (5,13,17,29)
    impossible,angles,lengths = [],[],[]
    for w in d["pred"]:
        n = w["id"]
        x,y = w["gas"][1:]
        a,b = x[1],y[1]
        area = hypot(*(a[i]*b[j]-a[j]*b[i] for i,j in combinations(range(4),2)))
        angles.append((degrees(atan2(area,sum(v*z for v,z in zip(a,b,strict=True)))),n))
        lengths.append((max(hypot(*a),hypot(*b))/min(hypot(*a),hypot(*b)),n))
        for i,j in combinations(range(4),2):
            def target(u):
                s,g = u
                # Unrestricted gas forecast in exact rational arithmetic
                # on the stored decimal values. No even fit or odd signs.
                return (F(str(s[i]))*F(str(s[j]))+F(str(g[i]))*F(str(g[j])))/2
            gap = abs(target(x)-target(y))
            if gap>F(6,100):
                impossible.append([n,norms[i],norms[j],float(gap)])
    require(len(impossible)==36)
    for a,b in zip(impossible,scores["diagnostics"]["incompatible"],strict=True):
        require(a[:3]==b[:3] and abs(a[3]-b[3])<1e-12)
    print("Incompatible",len(impossible),"levels",len({v[0] for v in impossible}))
    print("Maximum spread",max(impossible,key=lambda t:t[3]))
    print("Maximum angle (deg, id)",max(angles),"maximum length ratio",max(lengths))
    print("IDs 48 and 57",[(angles[i],lengths[i]) for i in (48,57)])


if __name__=="__main__":
    main()

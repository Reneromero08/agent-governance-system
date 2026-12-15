"""Derive the seven-prime obstruction independently and bind it to the Lean table.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cover255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from itertools import combinations
from pathlib import Path
import json
from math import comb
from fractions import Fraction as F

from frontier255 import CHANNELS,target_list,angles,portfolio
from peel227 import lock,save,digest,encoded,mode,need


def rates(p,z):
    # Expand (a+bi)^n by even binomial coefficients, independently
    # of the recurrence and the rational risk computations.
    a,b = z
    out = {}
    for n in CHANNELS:
        c = abs(sum((-1)**i*comb(n,2*i)*a**(n-2*i)*b**(2*i)
                    for i in range(n//2+1)))
        z0 = 95*p**(2+n//2)
        k = next(i for i in range(32) if z0<=600000*c*2**i)
        out[n] = k
    return out


def obstruction(data):
    # A harder target can replace any target whose winning set contains
    # it. Thus testing the inclusion-minimal sets loses no small witness.
    sets = {p:sum(1<<(a//4-1) for a in r["winners"]) for p,r in data.items()}
    sub = [p for p,m in sets.items() if not any(o!=m and (o&m)==o for o in sets.values())]
    missed = set()
    for keys in combinations(range(32),4):
        union = sum(1<<i for i in keys)
        missed.add(sum(1<<i for i,p in enumerate(sub) if not sets[p]&union))
    # Every four-channel choice must miss at least one selected target.
    # It suffices to hit the minimal sets of missed targets.
    small = []
    for m in sorted(missed,key=lambda v:(v.bit_count(),v)):
        if not any((m&v)==v for v in small):
            small.append(m)
    counts = []
    for k in range(1,len(sub)+1):
        good = []
        for seq in combinations(range(len(sub)),k):
            mask = sum(1<<i for i in seq)
            if all(mask&v for v in small):
                good.append(sorted((sub[i] for i in seq),key=lambda p:(sets[p].bit_count(),p)))
        counts.append(len(good))
        if good:
            break
    witnesses = good[0]
    table = [data[p]["winners"] for p in witnesses]
    code = lock("PeakGrid.lean").decode().split("def seven : List (List Nat) :=")[1].split("theorem channels")[0]
    need(json.loads(code.strip())==table,"Lean premise drift")
    drops = []
    for p in witnesses:
        keys = next(s for s in combinations(CHANNELS,4)
                    if all(set(s)&set(data[q]["winners"]) for q in witnesses if q!=p))
        drops.append(dict(removed=p,feasible=keys))
    return dict(required=witnesses,table=table,smaller=counts,relax=drops,
                reduced=sub,constraints=len(small))


def replay():
    book = json.loads(lock("frontier255.json"))
    data = angles()
    need(json.loads(encoded(portfolio(data)))==book["portfolio"],"Optimizer drift")
    for p,z in target_list().items():
        row = data[p]
        alt = rates(p,z)
        need(alt==row["depths"],"Alternative Gaussian expansion")
        need(alt=={int(k):v for k,v in book["rows"][str(p)]["depths"].items()},"Table drift")
        need(row["winners"]==book["rows"][str(p)]["winners"],"Eligible set drift")
    return obstruction(data)


if __name__=="__main__":
    write = mode()
    cert = replay()
    print(cert["required"],cert["smaller"])
    pins = {k:digest(lock(k)) for k in ("frontier255.py","frontier255.json","PeakGrid.lean")}
    pins["cover255.py"] = digest(Path(__file__).read_bytes())
    save("cover255.json",encoded(dict(inputs=pins,**cert)),write)

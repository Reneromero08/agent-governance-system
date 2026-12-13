"""Replay the stored rational bases without a numerical optimizer and check the binary decision theorem.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify_bit194.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
import json

import numpy as np

from band194 import P, check, finish, options, pins, require
from box194 import ORIGIN, endpoint
from exchange188 import align
from joint_uncertainty194 import rat
from shared194 import matrices
from theory194 import proof

D = F(6,1000)


def value(X,B,y,sense,cert):
    free = cert["free"]
    require(len(free)==len(y)-4 and len(set(free))==len(free)
            and all(0<=i<len(B[0]) for i in free), "Invalid basis")
    result = endpoint(X,B,y,sense,free)
    v = F(result["value"])
    require(result["pivots"]==0 and sense*v==F(result["bound"]), "Final basis not optimal")
    return v


def section(X,B,y,j,a,b,sense,cert):
    require(-1 <= a <= b <= 1, "Sensor range")
    t = [(a+b)*row[j]/2 for row in B]
    w = [q-v for q,v in zip(y,t,strict=True)]
    z = [row.copy() for row in B]
    for row in z:
        row[j:j+1] = [] if a==b else [row[j]*(b-a)/2]
    return value(X,z,w,sense,cert)


def replay(packets,fits,cases,data,write):
    records = data["records"]
    cuts, blocked, hard, recovered = Counter({str(p):0 for p in P}), 0, [], 0
    ambiguous = set()
    jobs = list(enumerate(zip(packets,fits,cases,strict=True)))
    for i,(packet,fit,row) in (jobs if write else jobs[::-1]):
        a,d,_,y,b = matrices(np.array(packet)/1e6,fit["r"],fit["raw"])
        X,B = [[list(map(rat,v)) for v in m] for m in (np.column_stack((a,d)),b)]
        y = list(map(rat,y))
        L,U = [value(X,B,y,s,row[key]) for s,key in ((-1,"lower"),(1,"upper"))]
        require(L<=U and (L,U)==tuple(F(row[k]["value"]) for k in ("lower","upper")),
                "Bad initial endpoints")
        if U-L <= D:
            continue
        ambiguous.add(str(i))
        record = records[str(i)]
        require(set(record["rows"])==set(cuts), "Sensor coverage")
        choices = []
        strong = 0
        for j,p in enumerate(P):
            test = record["rows"][str(p)]
            if test["verdict"]=="cut":
                c,side = F(test["cut"]), test["orientation"]
                require(side in (-1,1), "Invalid direction")
                bottom,top = [(F(-1),c),(c,F(1))][::side]
                A = section(X,B,y,j,*bottom,1,test["lower_max"])
                C = section(X,B,y,j,*top,-1,test["upper_min"])
                require(L<=A<=L+D and U-D<=C<=U, "Invalid reply")
                choices.append(p)
                cuts[str(p)] += 1
            else:
                require(test["verdict"]=="collision", "Unresolved")
                c = F(test["reading"])
                A = section(X,B,y,j,c,c,-1,test["low"])
                C = section(X,B,y,j,c,c,1,test["high"])
                require(L<=A<=C<=U and A<U-D and C>L+D, "No collision")
                require(test["unlimited_fails"]==(C-A>D), "Wrong obstruction")
                strong += int(C-A>D)
        require(choices==record["choices"], "Wrong choice")
        recovered += int(bool(choices))
        blocked += strong
        if strong==len(P):
            hard.append(i)
    require(ambiguous==set(records) and blocked==data["strong"], "Panel mismatch")
    n = len(P)*len(records)
    k = sum(cuts.values())
    require(cuts==data["fixed"] and recovered==data["adaptive"] and
            data["counts"]==dict(cut=k, collision=n-k, unresolved=0), "Count mismatch")
    require(data["tests"]==dict(mixed=0<k<n,no_universal=max(cuts.values())<len(records)),
            "Prediction mismatch")
    safe = len(packets)-len(records)
    return dict(cases=n,optimal_bases=2*(n+len(packets)),unlimited_every_prime=sorted(hard),
                certified=safe,adaptive=safe+recovered,fixed=safe+max(cuts.values()),
                records_sha256=sha256(json.dumps(records,sort_keys=True).encode()).hexdigest())


def run(write):
    src = pins(*ORIGIN,"Binary.lean","theory194.py","verify188.py","verify_bit194.py",
               "BIT194.md","box.json","bit194.py","bit.json","catalogue.json","exchange188.py")
    receipt = proof("Binary", ("binary",))
    inputs = check("public.json")
    require(tuple(inputs["primes"])==P, "Order")
    packets = inputs["packets"]
    fits = [t["fit"]["wide"] for t in check("predictions.json")["rows"]["moving"]]
    audit = replay(packets,fits,check("box.json")["rows"],check("bit.json"),write)
    # This comparison is retrospective and kept outside the decision code.
    forms = align(check("catalogue.json")["forms"],packets)
    signs = {}
    for grid in ("first","second"):
        correct = [all((fit["raw"][j]>=0)==(f[grid][p-1]>=0) for j,p in enumerate((41,43)))
                   for fit,f in zip(fits,forms,strict=True)]
        signs[grid] = sum(correct)
    print(receipt["status"],audit,signs)
    finish("bit_audit.json",src,write,proof=receipt,replay=audit,joint_signs=signs,
           scope="Rational linear model. Sign comparison after opening this panel.")


if __name__ == "__main__":
    run(options(__doc__).write)

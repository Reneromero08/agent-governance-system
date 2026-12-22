"""Integer-only whole-segment checks on pairs of Bernstein records.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error segment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired Hecke span over one certified Picard window
OFF-FRAME: theory using supplied inversion and chamber on a previously occupied window
"""
import hashlib
import json
from math import isqrt
from pathlib import Path
import sys

N = 24
SCALE = 10**18
D = 256
FIELDS = ("even","odd","plus","minus")


def need(ok,why):
    if not ok:
        raise ValueError(why)


def read():
    raw = Path("pair.json").read_bytes()
    need(hashlib.sha256(raw).hexdigest() ==
         "b27905a30f373a0b06228e5fe176c51a6df79344d1cfff57586b83e6f636dd25","panel drift")
    data = json.loads(raw)
    need(data["scale"]==SCALE and data["degree"]==N and len(data["rows"])==12,"grid")
    return data


def divide(b):
    # de Casteljau at 1/2 with directed integer rounding in the original scale.
    left,right = [b[0]],[b[-1]]
    while len(b)>1:
        b = [((l+u)//2,(r+v+1)//2) for (l,r),(u,v) in zip(b,b[1:])]
        left.append(b[0])
        right.append(b[-1])
    return left,right[::-1]


def cells(b,parts):
    if parts==1:
        yield min(x for x,_ in b),max(y for _,y in b)
        return
    need(parts%2==0,"dyadic")
    for half in divide(b):
        yield from cells(half,parts//2)


def panels(row,data):
    # Differentiate BEFORE subdivision, in units of t.
    result = {}
    for k in FIELDS[:2]:
        b = row[k]
        need(len(b)==N+1 and all(l<=r for l,r in b),"coefficient")
        db = [(N*(u-r),N*(v-l)) for (l,r),(u,v) in zip(b,b[1:])]
        for key,c,e in ((k,b,data["value_error"]),(k+"D",db,data["slope_error"])):
            result[key] = [(l-e,r+e) for l,r in cells(c,D)]
    for j in range(D):
        p = {k:v[j] for k,v in result.items()}
        for suffix in ("","D"):
            l,r = p["even"+suffix]
            a,b = p["odd"+suffix]
            p["plus"+suffix] = (l+a,r+b)
            p["minus"+suffix] = (l-b,r-a)
        yield p


def sign(v):
    l,r = v
    return int(l>0)-int(r<0)


def margin(v):
    return max(0,v[0],-v[1])


def roots(tape,k):
    # Group consecutive unresolved boxes. Strict derivative on their union
    # and opposite outer signs certify a single simple root, even on a seam.
    out = []
    j = 0
    while j<len(tape):
        if sign(tape[j][k]):
            if j and sign(tape[j-1][k]):
                need(sign(tape[j-1][k])==sign(tape[j][k]),"broken continuity")
            j += 1
            continue
        i = j
        while j<len(tape) and not sign(tape[j][k]):
            j += 1
        slopes = {sign(b[k+"D"]) for b in tape[i:j]}
        left = sign(tape[i-1][k]) if i else None
        right = sign(tape[j][k]) if j<len(tape) else None
        at_zero = i==0 and k=="odd"  # exact odd symmetry
        success = right in (-1,1) and slopes=={right} and (at_zero or left==-right)
        out.append(dict(lo=i,hi=0 if at_zero else j,simple=success,direction=right,
                        even=[min(b["even"][0] for b in tape[i:j]),
                              max(b["even"][1] for b in tape[i:j])]))
    return out


def certificate(data):
    tape = [c for row in data["rows"] for c in panels(row,data)]
    need(len(tape)==12*D,"length")
    gap = [isqrt(margin(p["even"])**2+margin(p["odd"])**2) for p in tape]
    results = {k:roots(tape,k) for k in FIELDS}
    return dict(scale=SCALE,divisor=D,cells=len(tape),quadrature_lower=min(gap),
                unresolved=[i for i,g in enumerate(gap) if not g],
                complete=all(z["simple"] for r in results.values() for z in r),roots=results)


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    result = certificate(read())
    if sys.argv[1:]:
        need(result==json.loads(Path("segment.json").read_bytes()),"record drift")
        print("Segment proof reproduced")
    else:
        print(json.dumps(result,indent=1))

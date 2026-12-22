"""Exact rational audit of the stored enclosures, including all error directions.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error gate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rejection by a second cusp on primitive twists
OFF-FRAME: theory with supplied character and old family, held-out primitive sources
"""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import sys


def need(x,s):
    if not x:
        raise ValueError(s)


def compare(row,insiders,bits,S,tail):
    # Midpoint of each coordinate box, conservative Euclidean charge
    # via its L1 half-width plus the omitted series radius.
    def disk(r):
        point = []
        rad = tail
        for lo,hi in r["gas"]:
            need(lo<=hi,"coordinate")
            point.append(F(hi+lo,2*S))
            rad += F(hi-lo,2*S)
        return point,rad
    p,r = disk(row)
    results = []
    for member in insiders:
        q,t = disk(member)
        dist2 = sum((x-y)**2 for x,y in zip(p,q))
        need(dist2>(r+t)**2,"underresolved pair")
        tests = []
        for b in range(bits, bits+13):
            bound = F(2,2**b)
            if dist2>(bound+r+t)**2:
                tests.append("disjoint")
                break
            tests.append("overlap" if bound>=r+t and dist2<=(bound-r-t)**2 else "open")
        results.append(dict(label=member["paths"][0],tests=tests))
    return results


def assess():
    old = Path("../blind_projection/results.json").read_bytes()
    need(sha256(old).hexdigest()=="73504464b3cffe18a40ced34477977ce97509f73f42d42adf49eff0f4fe2c00e","historical")
    profiles = {x["k"]:x["common"] for x in json.loads(old)["panels"] if x["N"]==16}
    data = json.loads(Path("readings.json").read_bytes())
    S = data["scale"]
    need(S==10**12 and data["gas_radius_denominator"]==1024**2,"scale")
    need([p["k"] for p in data["panels"]]==list(range(36,97,12)),"family")
    panels = []
    for p in data["panels"]:
        k,bits = p["k"],p["bits"]
        need(p["common"]==profiles[k],"signature")
        inside = [x for x in p["rows"] if x["sign"]==0]
        outside = [x for x in p["rows"] if x["sign"]!=0]
        need(len(inside)==k//12 and len(outside)==k//12-1,"census")
        need(sorted(x["paths"] for x in inside)==[[i] for i in range(len(inside))],"labels")
        prices = []
        collisions = []
        margin = S
        for j,x in enumerate(inside+outside):
            lo,hi = [F(v,S) for v in x["reading"]]
            need(0<=hi-lo<=F(2,S),"tick width")
            # Directly check the closed error interval, not the producer's label.
            cut = F(29,20)
            a,b = lo-F(1,64),hi+F(1,64)
            if j<len(inside):
                gap = min(cut-b,cut+a)
            else:
                gap = a-cut if x["sign"]==1 else -cut-b
                need(x["sign"] in (-1,1) and lo>F(3*x["sign"],2)-F(12,1000)
                     and hi<F(3*x["sign"],2)+F(12,1000),"outer band")
                compares = compare(x,inside,bits,S,F(1,1024**2))
                collisions.append([r["label"] for r in compares if r["tests"][0]=="overlap"])
                first = max(len(r["tests"]) for r in compares)
                complete = all(r["tests"][-1]=="disjoint" for r in compares)
                sharp = first==1 or any(len(r["tests"])==first and r["tests"][-2]=="overlap"
                                       for r in compares)
                prices.append(dict(extra=first-1 if complete else None,sharp=sharp and complete,
                                   tests=compares))
            need(gap>0 and x["decision"]==x["sign"],"gate")
            margin = min(margin,int(S*gap))
        counts = [len(x["paths"]) if x["paths"] else None for x in outside]
        panels.append(dict(k=k,gas_bits=bits,paths=counts,overlaps=collisions,
                           margin_ticks=margin,prices=prices))
    return dict(scale=S,panels=panels)


if __name__=="__main__":
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    result = assess()
    if sys.argv[1:]:
        need(result==json.loads(Path("audit.json").read_bytes()),"drift")
        print("Gate and full complex access replayed")
    else:
        with Path("audit.json").open("x") as out:
            print(json.dumps(result,indent=1),file=out)

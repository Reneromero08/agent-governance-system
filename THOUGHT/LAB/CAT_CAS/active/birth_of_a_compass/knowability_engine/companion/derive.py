"""Generate the companion operator from integer forms before counting any shell.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: principal forms, index-two sublattices and integer operations.
VERIFICATION INPUTS: none. Independent shell counts are reserved for check.py.
"""
from math import gcd, isqrt
import json
import sys
from pathlib import Path


def reduce_form(a,b,c):
    # Fold orientation. A shear puts the mixed term in [-a,a].
    while True:
        j = (a-b)//(2*a)
        b,c = b+2*a*j, c+b*j+a*j*j
        if a <= c:
            return (a,abs(b),c)
        a,c = c,a


def directions(f):
    a,b,c = f
    # x even, y even, same parity
    forms = [(4*a,2*b,c),(a,2*b,4*c),(a+b+c,2*b+4*c,4*c)]
    neighbours, lifts = [], []
    for row in forms:
        common = gcd(*row)
        if common not in (1,2):
            raise ValueError(row)
        simple = reduce_form(*(v//common for v in row))
        (neighbours if common==2 else lifts).append(simple)
    if len(neighbours)!=2 or len(lifts)!=1:
        raise ValueError("outside split-prime model")
    return neighbours,lifts[0]


def possible(d):
    result = []
    for a in range(1,isqrt(d//3)+1):
        for b in range(1,a+1,2):
            c,rem = divmod(d+b*b,4*a)
            if not rem and a<=c and gcd(a,b,c)==1:
                result.append((a,b,c))
    return result


def times(m,v):
    return [sum(x*y for x,y in zip(row,v,strict=True)) for row in m]


def build(c):
    seed = (1,1,c)
    orbit = [seed]
    edges, lifts = [], []
    for f in orbit:
        ns, g = directions(f)
        for v in ns:
            if v not in orbit:
                orbit.append(v)
        edges.append(ns)
        lifts.append(g)
    # Only the stopping test uses the independent Gauss enumeration.
    all_forms = possible(4*c-1)
    missing = sorted(set(all_forms)-set(orbit))
    if not set(orbit)<=set(all_forms):
        raise ValueError("bad reduction")
    t = [[pair.count(v) for v in orbit] for pair in edges]
    # Before observing any shell, propagate the unit vector using the
    # two-axis count. Count their intersection once. index 0 denotes n=1.
    e = [1]+[0]*(len(orbit)-1)
    power = [e,times(t,e)]
    zero = [0]*len(orbit)
    restricted = [e,zero]
    for j in range(2,9):
        col = [x-y for x,y in zip(times(t,power[-1]),power[-2],strict=True)]
        restricted.append(power[-2])
        power.append(col)
    return dict(seed=seed,forms=orbit,lifts=lifts,operator=t,missing=missing,
                decision="abstain_global" if missing else "orbit_complete",
                base_powers=power,restricted_powers=restricted)


def construct():
    return [build(c) for c in (6,12,18,58)]


if __name__=="__main__":
    data=construct()
    path=Path(__file__).with_name("geometry.json")
    if sys.argv[1:]==["--predict"]:
        with path.open("x") as fp:
            fp.write(json.dumps(data,indent=2)+"\n")
    elif sys.argv[1:]!=["--check"] or json.loads(path.read_text())!=json.loads(json.dumps(data)):
        raise ValueError("geometry drift")
    for row in data:
        print(row["seed"],row["operator"],row["decision"],len(row["missing"]))

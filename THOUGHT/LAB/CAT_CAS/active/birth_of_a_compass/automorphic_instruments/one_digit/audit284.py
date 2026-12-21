"""Audit the distinction between loose archive boxes and one shared true response.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit284.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover coefficient addresses using Hecke identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: anonymous signed monitor channels on the fixed archive
"""
from itertools import combinations, permutations
from math import lcm
from pathlib import Path
import json

from design282 import Q, check, pin, save
from verify280 import panel
from verify283 import TICK, ERROR, read_slot, contrasts
from verify284 import ID, decode

REVERSE = (0,1,6,3,4,5,2)
H = Q(3,10000)


def witness(row):
    # A point in the ID 53 box satisfying the three exact equations.
    # This is a local response example, no global existence assertion.
    x,_,b,c,u,_,_ = [sum(a)/2 for a in row]
    y = x*x-1
    truth = (x,y,b,c,u,x*u,y*b)
    check(all(l<=v<=h for (l,h),v in zip(row,truth,strict=True)),"outside")
    rival = (x,y,-b,c,u,x*u,-y*b)
    observed = tuple(rival[k] for k in REVERSE)
    change = max(abs(t-r) for t,r in zip(truth,observed,strict=True))
    check(0<change<Q(ERROR,TICK),"normal frame error")
    plan = json.loads(Path("access283.json").read_bytes())["design"]["answer"]
    tags = plan["tags"][1]
    program = contrasts(tags,plan["contrasts"][1])
    windows = []
    for t,r in zip(truth,observed,strict=True):
        trace = [sign*t*TICK for sign in tags]
        check(all(abs(v-sign*r*TICK)<=ERROR for sign,v in zip(tags,trace,strict=True)),"trace")
        l,h = read_slot(trace,program)
        center = (l+h)/(2*program[0]*TICK)
        windows.append((center-H/2,center+H/2))
    s = lcm(*(t.denominator for pair in windows for t in pair))
    answers = decode([tuple(int(t*s) for t in a) for a in windows],s,[(0,4,5),(1,2,6)])
    check({ID,REVERSE}<=answers,"witness invisible")
    return dict(truth=list(map(str,truth)),rival=list(map(str,rival)),change=str(change),
                survivors=sorted(answers))


def audit():
    design = json.loads(Path("frozen284.json").read_bytes())
    result = json.loads(Path("score284.json").read_bytes())
    check(all(pin(k)==v for k,v in result["inputs"].items()),"score provenance")
    check(all(pin(k)==v for k,v in design["inputs"].items()),"archive provenance")
    # Check rigidity independently by enumerating all seven positions.
    rigid = [p for p in permutations(ID) if p[:2]==(0,1) and
             {p[4],p[0]}=={0,4} and {p[1],p[2]}=={1,2} and p[5:]==(5,6)]
    check(rigid==[ID],"diagram")
    raw = result["outer"]["full"]
    check(not raw["missing"],"law contradicted")
    rows = panel()
    def boxes(i):
        return [rows[i][1][tuple(k)] for k in design["addresses"]]
    support = {tuple(k):set(v) for k,v in raw["wrong"]}
    check({p:ids for p,ids in support.items() if len(ids)>1}=={REVERSE:{53,62}},"shared")
    counts = {}
    for n in (2,3):
        counts[n] = sum(not any(ids.issuperset(pair) for ids in support.values())
                        for pair in combinations(range(76),n))
    # If B maps to D=YB, reversal with readings within H of the same truth
    # requires |B| |1-Y^2| <= H(1+|Y|+H+|D|).
    bounds = {}
    for i in sorted(support[REVERSE]):
        _,y,b,_,_,_,d = boxes(i)
        ymax = max(map(abs,y))
        check(ymax<1 and b[0]>0,"sign range")
        low = b[0]*(1-ymax*ymax)
        high = H*(1+ymax+H+max(map(abs,d)))
        bounds[i] = dict(residual_min=str(low),allowed_max=str(high),excluded=low>high)
        print(i,float(low),float(high))
    check(bounds[62]["excluded"],"no stronger conclusion")
    # A fixed dead wire cannot be oriented, even with arbitrarily many rows.
    # Two wirings exchange positions 0 and 1. The respective bad wire copies
    # the other, producing the same seven readings for every input.
    for i in range(76):
        a = boxes(i)
        b = [a[1],a[0]]+a[2:]
        a[1] = a[0]
        b[0] = b[1]
        check(a==b,"fault mimic")
    example = witness(boxes(53))
    print(counts,float(Q(example["change"])),example["survivors"])
    return dict(inputs={f:pin(f) for f in ("audit284.py","score284.json")},
                unique_subsets=counts,reversal=bounds,witness53=example,
                identical_permanent_fault_rows=len(rows))


if __name__=="__main__":
    save("audit284.json",audit())

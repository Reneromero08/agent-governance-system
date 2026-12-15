"""Check whether the frozen purchases still work when the first error is arbitrary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh coverage253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import ceil
from pathlib import Path
import json

from cube253 import lookup
from grade253 import load
from peel227 import lock,digest,encoded,mode,need,save
from predict253 import TIERS,NOISE,BUDGET,root,U
from precision252 import Reader

FILES = ("envelope253.json","envelope253.py","predict253.py","budgets253.json",
         "dense251.txt","grades253.json","repair253.json","repair253.py")


def lower_transport(r,b):
    # Evaluate a LOWER bound on the original transport policy's radius,
    # uniformly over all legal pilots. The true center belongs to every
    # such pilot's uncertainty set. Use its absolute moments and roots.
    # If the policy cannot take a square root it already rejects this b.
    S,_,H,_ = r.z
    n = F(NOISE,2**b)
    es,_,ef,eg = [a*n for a in r.errors]
    z = 2*n*r.gap_slope+es**2
    if r.rad<=z:
        return None
    dx = z/(root(r.rad)[1]+root(r.rad-z)[1])
    dt = (eg+abs(r.l/r.h)*(abs(S)*ef+abs(H)*es+es*ef))/abs(r.k)
    dy = (r.X*ef+(abs(H)+ef)*dx)/abs(r.h)
    return (dt+dy)/2


def replay():
    budgets = load("budgets253.json")["rows"]
    ranges = load("envelope253.json")["rows"]
    tape = [list(map(int,r.split())) for r in lock("dense251.txt").splitlines()]
    base = load("grades253.json")["rows"]
    repaired = load("repair253.json")["rows"]
    rows = []
    for i,(x,span,first,second) in enumerate(zip(tape,ranges,base,repaired,strict=True)):
        r = Reader(37,x)
        pilots = budgets[5*i:5*i+5]
        prices = {k:span[k] for k in ("primary","raw")}
        floor = next(b for b in TIERS if (v:=lower_transport(r,b)) is not None and v<=BUDGET)
        prices["transport"] = [floor,span["transport_max"]]
        checks = {}
        for k,(lo,hi) in prices.items():
            need(all(lo<=a[k]<=hi for a in pilots),"Pilot range")
            states = {}
            for label,result in (("original",first),("repaired",second)):
                c = result["cost"]
                failed = any(lookup(c,a[k])=="miss" for a in pilots)
                safe = lookup(c,lo)=="pass"
                need(not (safe and failed),"Contradictory certificates")
                states[label] = "pass" if safe else "miss" if failed else "open"
            checks[k] = states
        rows.append(dict(bounds=prices,status=checks,prior=(
            ceil(lower_transport(r,floor-1)*U) if floor and
            lower_transport(r,floor-1) is not None else None)))
    return rows


def run(write):
    rows = replay()
    for tag in ("original","repaired"):
        for arm in ("primary","raw","transport"):
            outcomes = [w["status"][arm][tag] for w in rows]
            print(tag,arm,{s:outcomes.count(s) for s in ("pass","open","miss")},
                  "open",[j for j,v in enumerate(outcomes) if v=="open"])
    print("Level 57",rows[57])
    src = {k:digest(lock(k)) for k in FILES}
    src["coverage253.py"] = digest(Path(__file__).read_bytes())
    save("coverage253.json",encoded(dict(inputs=src,rows=rows)),write)


if __name__=="__main__":
    run(mode())

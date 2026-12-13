"""Compute the attainable weights, allowed gas replies and optimal mixed bit before scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B questions196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as F
import numpy as np

from band196 import P, TARGETS, check, finish, options, pins, require
from choose188 import loan
from forecast196 import LINKS
from forecast194 import symbol
from bit194 import investigate
from box194 import endpoint, propose
from joint_uncertainty194 import rat
from mixed196 import GOAL, sensor
from shared194 import matrices

SOURCE = ("questions196.py","mixed196.py","bit194.py","BIT194.md","box194.py","BOX194.md",
          "joint_uncertainty194.py","COMPLEX194.md","predictions.json",*LINKS)


def problem(packet,initial,shared):
    x,receipt = loan([q/1e6 for q in packet])
    a,d,_,y,b = matrices(x,initial["r"],initial["raw"])
    X = [list(map(rat,r)) for r in np.column_stack((a,d))]
    B = [list(map(rat,r)) for r in b]
    center = [*shared["raw"],shared["extra"]]
    return X,B,list(map(rat,y)),center,receipt


def endpoints(X,B,y,center,index):
    order = list(range(4))
    order[2],order[index] = order[index],order[2]
    V = [[row[j] for j in order] for row in X]
    args = [np.array(t,dtype=float) for t in (V,B,y,[center[j] for j in order])]
    out = []
    for s in (-1,1):
        basis = propose(*args,s)
        out.append(endpoint(V,B,y,s,basis))
    L,U = (F(t["value"]) for t in out)
    require(L<=U,"Empty interval")
    return dict(lower=out[0],upper=out[1],radius=float((U-L)/2))


def interval(row):
    return tuple(F(row[key]["value"]) for key in ("lower","upper"))


def details(boxes):
    bounds = [interval(t) for t in boxes]
    signs = [(True if lo>=0 else False if hi<0 else None) for lo,hi in bounds[:2]]
    lower,upper = map(symbol,bounds[0])
    bins = [] if None in (lower,upper) else list(range(lower,upper+1))
    return dict(signs=signs,bins=bins,
                qualifies=all(hi-lo<=F(1,50) and p*max(abs(lo),abs(hi))**2<=(p+1)**2
                              for (lo,hi),p in zip(bounds,TARGETS,strict=True)))


def ask(packet,initial,shared):
    X,B,y,center,receipt = problem(packet,initial,shared)
    boxes = [endpoints(X,B,y,center,j) for j in range(3)]
    out = dict(receipt=receipt,boxes=boxes,gas=details(boxes),single=None,mixed=None)
    L,U = interval(boxes[2])
    if U-L>GOAL:
        out["single"] = investigate(packet,initial,shared,L,U)
        try:
            result = sensor(X,B,y,L,U,center)
        except ValueError as err:
            result = dict(error=str(err))
        out["mixed"] = result
    return out


def run(write):
    src = pins(*SOURCE)
    public = check("public.json")
    require(tuple(public["primes"])==P,"Prime order")
    forecasts = check("predictions.json")
    jobs = list(enumerate(zip(public["packets"],forecasts["rows"]["moving"],
                              forecasts["fits"],strict=True)))
    rows = []
    for i,(packet,prior,fit) in (jobs if write else jobs[::-1]):
        row = ask(packet,prior["fit"]["wide"],fit["values"]["shared"])
        rows.append(row)
        if row["single"]:
            choices = row["single"]["choices"]
            mixed = row["mixed"]
            print("Packet",i,"cuts",choices,"mixed",mixed.get("error") or
                  (float(F(mixed["value"])),(mixed["reduced"] or {}).get("primes")),flush=True)
    if not write:
        rows.reverse()
    print("No question",sum(t["single"] is None for t in rows),"of",len(rows),
          "gas",sum(t["gas"]["qualifies"] for t in rows))
    finish("questions.json",src,write,rows=rows)


if __name__ == "__main__":
    run(options(__doc__).write)

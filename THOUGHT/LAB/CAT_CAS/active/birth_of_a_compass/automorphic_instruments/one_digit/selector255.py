"""Exclude the designed line itself from the outside-frequency check.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh selector255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import json
from functools import cache
from pathlib import Path
import numpy as np

from peel227 import digest,encoded,lock,mode,need,save
from spacing255 import (select,previous,ratios,MENU,BETA,N,P,R,X,
                        measure,rows,convert,U)


@cache
def selection():
    # The first survey counted the reflection of 53 into itself on
    # the edge grid. Replay the four affected candidates without it.
    initial,weights = select()
    k = "edge"
    t = np.arange(N)*MENU[k]/2
    M = np.cos(np.outer(t,np.log(X)))
    Z = ratios(MENU[k])
    need(abs(Z[0]-P)<1e-9 and Z[1]==64,"Unexpected fixed point")
    Z = Z[Z>=64]
    outer = np.cos(np.outer(t,np.log(Z)))/Z**2
    subset = []
    for b in BETA:
        w = rows(M,b)
        subset.append(measure(t,k,b,w,M,outer,Z))
    edge = min(subset,key=lambda a:a["score"])
    valid = [v for v in initial["survey"] if v["name"]!=k]+subset
    winner = min(valid,key=lambda v:v["score"])
    need(winner==initial["chosen"],"Revisit the chosen instrument")
    book = dict(weights,old=previous()[0])
    book[k] = convert(rows(M,edge["beta"]))
    return dict(chosen=winner,edge=edge,survey=valid),book


def admissible(spec):
    # Proxy for signal contamination in four undamped line units.
    return all(2*v["modeled"]+64*v["outside"]<=2*U//1000 for v in spec["response"])


if __name__=="__main__":
    write = mode()
    raw = json.loads(lock("spacing255.json"))
    need(raw["inputs"]["spacing255.py"]==digest(lock("spacing255.py")),"Scout changed")
    rec,book = selection()
    need(admissible(rec["chosen"]) and not admissible(rec["edge"]),"Static risk order")
    hashes = {k:digest(encoded(v)) for k,v in book.items()}
    pins = {"spacing255.json":digest(lock("spacing255.json")),
            "selector255.py":digest(Path(__file__).read_bytes())}
    print(rec["chosen"],rec["edge"],flush=True)
    save("design255.json",encoded(dict(inputs=pins,row_digests=hashes,**rec)),write)

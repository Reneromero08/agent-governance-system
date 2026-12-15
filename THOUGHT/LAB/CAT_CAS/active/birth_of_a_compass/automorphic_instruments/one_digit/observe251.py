"""Commit predictions from magnitude packets before scoring the even sector.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh observe251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer prime invariants from odd angular magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimates coefficients under an unknown constant gain
"""

import json
import numpy as np

from angular229 import TICKS,forecast
from curiosity251 import RADII,SCALE,budget,choice,inspect,learn,menu,projector
from peel227 import digest,encoded,lock,mode,need,save


def compact(obj):
    if isinstance(obj,dict):
        return {str(k):compact(x) for k,x in obj.items()}
    if isinstance(obj,(list,tuple)):
        return list(map(compact,obj))
    if isinstance(obj,(float,np.floating)):
        return format(obj,".10f")
    return obj


def blind(packet,stress):
    queried = []
    def read(sigma):
        need(sigma==RADII[len(queried)],"Protocol order")
        queried.append(sigma)
        row = packet[str(sigma)]
        need(len(row)==budget(),"Budget")
        return row
    history = inspect(read,stress)
    need([t["sigma"] for t in history]==queried,"Unpaid read")
    return dict(history=history,paid=len(queried)*budget())


def predict(row):
    # The sign is inaccessible to the magnitude arms. The old decoder
    # gets only its own eight centered observations.
    old = list(map(float,forecast([x*(TICKS//SCALE) for x in row["baseline"]])["eight"]))
    arms = {name:blind(row,s) for name,s in (("clean",0),("plus",1),("minus",-1))}
    # Test additive gain changes, restoring the borrowed array after each one.
    altered = {str(k):np.array(row[str(k)],dtype=np.int64) for k in RADII}
    before = digest(b"".join(x.tobytes() for x in altered.values()))
    for x in altered.values():
        x += 17*SCALE
    need(blind(altered,0)==arms["clean"],"Gain dependence")
    for x in altered.values():
        x -= 17*SCALE
    need(before==digest(b"".join(x.tobytes() for x in altered.values())),"Restoration")
    return compact(dict(old=[old[0],*sorted(old[1:])],arms=arms,
                        bit_map=[-1,1] if np.sin(choice()*np.arctan(.5))>0 else [1,-1],
                        restored=before))


def run(write):
    raw = lock("waves251.json")
    bank = json.loads(raw)
    need((bank["n"],bank["budget"],bank["scale"])==(choice(),budget(),SCALE),"Design")
    need(all(digest(lock(p))==v for p,v in bank["inputs"].items()),"Input drift")
    rows = [predict(row) for row in bank["rows"]]
    need(len(rows)==76,"Archive count")
    data = encoded(dict(input=digest(raw),rows=rows,prices=compact(menu()),angle=choice(),
                        fit={str(k):list(map(str,v)) for k,v in learn(choice()).items()},
                        budget=budget(),proxy=compact(projector(budget())[1])))
    save("observe251.json",data,write)
    print("Predictions",len(rows),digest(data))


if __name__=="__main__":
    run(mode())

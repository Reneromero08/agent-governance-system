"""Apply the five frozen designs and two-site sign rule independently to each lift or lattice transcript.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh follow230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""

import json
import subprocess
from unittest.mock import patch

import numpy as np
from flint import ctx

import lattice229
from angular229 import TICKS,design,decode
from clocks230 import METHODS,plan,schedule
from picard230 import SEEDS,extend,solve,sum_rows
from produce230 import logs,RADIUS
from peel227 import HERE,digest,lock,encoded,mode,need,save

SRC = ("FOLLOW_PLAN230.md","clocks230.json","clocks230.py","follow230.py","picard230.json",
       "picard230.py","produce230.py","angular229.py","lattice229.py","peel227.py",
       "budget229.py","verify229.py")
STRESS = ("clean","plus","minus")


def observe(values,reader,test):
    need(len(values)==32,"Invalid size")
    row = {}
    i = 0
    for name in METHODS:
        L,z = reader[name]
        j = i+len(z)
        y = np.array(values[i:j])/TICKS
        outs = {}
        for label,e in zip(STRESS,(0,1,-1),strict=True):
            d = e*9.5e-6*np.sign(L[1])
            x = decode(y-np.log1p(d),L,z)
            outs[label] = [format(a,".12f") for a in x]
        row[name] = outs
        i = j
    diff = values[i+1]-values[i]
    if not test["positive"]:
        diff = -diff
    row["choice"] = (1 if diff>0 else -1) if abs(diff)>100*test["error"] else 0
    return dict(logs=values,pred=row)


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {n:digest(lock(n)) for n in SRC}
    packet = json.loads(lock("picard230.json"))
    budget = json.loads(lock("clocks230.json"))
    name = "follow230.json"
    if write:
        key = subprocess.check_output(["git","log","-1","--format=%H","--diff-filter=A","--",
                                       "FOLLOW_PLAN230.md"],cwd=HERE,text=True).strip()
    else:
        key = json.loads(lock(name))["seed"]
    need(len(key) in (40,64),"Missing plan commit")
    sites = tuple(s for m in (*METHODS,"sign") for s in plan(m)[0])
    reader = {n:design(*schedule(n)) for n in METHODS}
    for n,(L,z) in reader.items():
        need(np.all(np.sign(L[1])==budget["designs"][n]["direction"]),"Orientation")
    def decode_row(v):
        return observe(v,reader,budget["sign"])
    pairs = []
    for j,r in enumerate(SEEDS[1:],1):
        wave,errors = solve(r)
        need(max(errors)<1e-8,"Odd solve")
        table = extend(wave,RADIUS)
        y = sum_rows(table,RADIUS,tuple(map(float,sites)))[0][:2]
        rows = [decode_row(logs(x,(j-3)*np.log(2.))) for x in y]
        for k,row in enumerate(rows):
            old = packet["rows"][j-1][k]
            need(max(abs(a-b) for a,b in zip(row["logs"][-10:-2],old,strict=True))<=1,
                 "Original readings")
        pairs.append(rows)
        print("Replayed",r,flush=True)
    with patch.object(lattice229,"SITES",sites):
        fresh = [decode_row(v) for v in lattice229.produce(key)]
    need(len(fresh)==48,"Panel")
    data = encoded(dict(inputs=src,seed=key,ticks=TICKS,pairs=pairs,fresh=fresh))
    save(name,data,write)
    print("Sealed",digest(data))


if __name__=="__main__":
    run(mode())

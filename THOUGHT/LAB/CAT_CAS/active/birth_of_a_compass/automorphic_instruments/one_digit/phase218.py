"""Separate scalar sampling phase, sample density and local window width.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh phase218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from band218 import LOW, CEILING, SEALED, check, committed, finish, options, pins, require
import catalogue194 as cat
import discover
from pencil192 import SETTINGS

SRC = ("phase218.py","PHASE218.md","catalogue194.py","scan188.py","../hidden_37/discover.py",
       "pencil192.py","survey.json",*cat.LINKS)
STEP = cat.STEP
ORDER = ("origin","quarter","half","three","dense","narrow")


class Grid(cat.Physical):
    def __init__(self,*args):
        self.lock = Lock()
        self.calls = 0
        self.exact_calls = 0
        super().__init__(*args)

    def fit(self,*args,**kwargs):
        with self.lock:
            self.calls += 1
        return super().fit(*args,**kwargs)

    def exact(self,r):
        with self.lock:
            self.exact_calls += 1
        return super().exact(r)


def scan(a,b,ticks,values,arm,pool,write):
    phase = ORDER.index(arm)
    idx = ticks[phase::4] if phase<4 else ticks
    radius = STEP/4 if arm=="narrow" else STEP
    axis = 178+(idx/4)*STEP
    samples = [values[x] for x in axis]
    centers = [float(axis[j]) for j in range(1,len(axis)-1)
               if samples[j]<=min(samples[j-1],samples[j+1])]
    def mesh(*args):
        require(args==(-4,805),"Unexpected scalar mesh")
        return idx/4
    # Reuse precisely the same sampled values. Refinements still evaluate the grid.
    left = SimpleNamespace(fit=lambda r:(values[r],),refine=a.refine,improve=a.improve)
    for grid in (a,b):
        grid.calls = grid.exact_calls = 0
    with patch.object(cat,"np",SimpleNamespace(arange=mesh)),patch.object(discover,"STEP",radius):
        result = cat.scalar(left,b,write,pool)
    require(result["minima"]==len(centers) and a.exact_calls==b.exact_calls==3*len(centers),
            "Minima or full refinement count changed")
    cost = dict(samples=len(axis),first=a.calls,second=b.calls,
                first_exact=a.exact_calls,second_exact=b.exact_calls)
    return dict(radius=radius,centers=centers,cost=cost,scalar=result)


def distance(r,samples):
    q = min(samples,key=lambda x:abs(x-r))
    return dict(value=q,gap=abs(q-r))


def trace(f,matrix,scans):
    r = f["r"]
    mesh = 178+np.arange(-4,805)*STEP
    out = {}
    for arm,v in scans.items():
        centers = [x+cat.OFFSET for x in v["centers"]]
        full = v["scalar"]["accepted"]+v["scalar"]["rejected"]
        near = min(full,key=lambda t:abs(t["r"]-r))
        out[arm] = dict(count=sum(abs(x-r)<=v["radius"] for x in centers),
                        nearest=distance(r,centers),refined=near["r"],start=near["start"],
                        rejection=near.get("reasons",[]),gap=abs(near["r"]-r))
    return dict(r=r,neighbor=distance(r,[x["r"] for x in matrix if x is not f]),
                sample=distance(r,list(map(float,mesh+cat.OFFSET))),arms=out)


def compare(panel,scans):
    require(scans["origin"]["scalar"]==panel["scalar"],"Original scalar search drift")
    l,r = (g["accepted"] for g in panel["projections"])
    matrix = [cat.assemble(l[p["left"]],r[p["right"]],"matrix") for p in panel["pairing"]["pairs"]]
    miss = panel["overlap"]["left_unpaired"]
    base = set(range(len(matrix))) - set(miss)
    matches = {}
    for arm,v in scans.items():
        _,graph,flags = cat.merge(matrix,v["scalar"]["accepted"])
        if arm=="origin":
            require(graph==panel["overlap"] and flags==panel["flags"],"Original assignment drift")
        hit = {t["left"] for t in graph["pairs"]}
        matches[arm] = dict(hits=sorted(hit),gained=sorted(hit-base),lost=sorted(base-hit),
                            flags=flags,graph=graph)
    union = sorted({i for k in ORDER[:4] for i in matches[k]["hits"]})
    rows = {str(i):trace(matrix[i],matrix,scans) for i in miss}
    tests = dict(phase=bool(set(union)-base),
                 union=len(union)>max(len(matches[k]["hits"]) for k in ORDER[:4]),
                 narrow=len(matches["narrow"]["hits"])==len(matrix) and not matches["narrow"]["flags"]
                        and not matches["narrow"]["graph"]["right_unpaired"],
                 absent=any(x["arms"]["origin"]["count"]==0 for x in rows.values()))
    return dict(sets=matches,union=union,trace=rows,tests=tests)


def run(args):
    committed(*SEALED,"survey")
    src = pins(*SRC)
    require(1<=args.workers<=4 and STEP==1/400,"Settings")
    ticks = np.arange(-16,3220)
    axis = 178+(ticks/4)*STEP
    with patch.multiple(cat,LOW=LOW,CEILING=CEILING,OFFSET=LOW-178),ThreadPoolExecutor(max_workers=args.workers) as pool:
        a,b = [Grid(*setting,pool) for setting in SETTINGS]
        order = axis if args.write else axis[::-1]
        values = dict(zip(order,pool.map(lambda r:a.fit(r)[0],order),strict=True))
        require(a.calls==len(axis)==len(values),"Unshared or missing samples")
        scans = {}
        for arm in ORDER if args.write else reversed(ORDER):
            scans[arm] = scan(a,b,ticks,values,arm,pool,args.write)
            print(arm,scans[arm]["cost"],len(scans[arm]["scalar"]["accepted"]),flush=True)
        # Compare after every scalar proposal and admission is fixed.
        report = compare(check("survey.json"),scans)
    print("Union",len(report["union"]),report["tests"])
    finish("phase.json",src,args.write,step=STEP,initial_tick=int(ticks[0]),loss=[values[r] for r in axis],
           scans=scans,report=report,scope="Independent mesh proposals on the existing physical grids. "
           "Paired matrix indices are zero-based. No catalogue or forecast replacement.")


if __name__=="__main__":
    run(options(__doc__))

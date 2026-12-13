"""Locate the disagreement without dropping any candidate and test three registered repairs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pencil216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.linalg import eigvals

from band216 import LOW, CEILING, SEALED, committed, check, finish, options, pins, require
import catalogue194 as cat
from pencil192 import HALF, SETTINGS, pair, project

SRC = ("pencil216.py","PENCIL216.md","survey.json","catalogue194.py",*cat.LINKS)
RADIUS = .000075


def finer(grid):
    count,n,m = grid.poly.shape
    seed = 538182
    scale = np.linalg.norm(grid.poly,axis=(0,1))
    q,_ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n,m)))
    pol = q.T@(grid.poly/scale)
    t = np.arange(1601)/800-1
    edge = (chebvander(t/HALF,count-1)@pol.reshape(count,-1)).reshape(len(t),m,m)
    choices = []
    finite = 0
    for i,(u,v) in enumerate(zip(edge[:-1],edge[1:])):
        values = eigvals(-u,v-u)
        finite += int(np.count_nonzero(np.isfinite(values)))
        for z in values:
            if np.isfinite(z) and -.5<=z.real<=1.5 and abs(z.imag)<=.1:
                choices.append(dict(cell=i,projected=float(192+(i+z.real)/800),imag=float(z.imag/800)))
    return dict(m=m,n=n,seed=seed,tested=m*1600,finite=finite,proposals=choices)


def refined(grid,proposals):
    with patch.object(cat,"project",return_value=proposals):
        return cat.refined(grid,1)


def transfer(grid,seeds):
    rows = [dict(projected=r-(LOW-192)) for r in seeds]
    return refined(grid,dict(proposals=rows))


def locate(a,proposals):
    near = min(proposals,key=lambda t:abs(t["projected"]-a))
    gap = abs(a-near["projected"])
    return dict(gap=gap,windows=gap/RADIUS,within=gap<=RADIUS,nearest=near)


def compare(left,second,scalar,base):
    p = pair(left,second)
    matrix = [cat.assemble(left[v["left"]],second[v["right"]],"matrix") for v in p["pairs"]]
    union,match,flags = cat.merge(matrix,scalar)
    return dict(pairing=p,match=match,flags=flags,covered=not match["right_unpaired"] and not flags,
                union=len(union),gained=sorted(set(base["left_unpaired"])-set(p["left_unpaired"])),
                lost=sorted(set(p["left_unpaired"])-set(base["left_unpaired"])))


def run(args):
    committed(*SEALED)
    require(1<=args.workers<=4,"Workers")
    src = pins(*SRC)
    panel = check("survey.json")
    first,second = panel["projections"]
    left,right = first["accepted"],second["accepted"]
    pairs = pair(left,right)
    require(pairs==panel["pairing"],"Prior geometry changed")
    missing = pairs["left_unpaired"]
    with patch.multiple(cat,LOW=LOW,CEILING=CEILING,OFFSET=LOW-178),ThreadPoolExecutor(max_workers=args.workers) as pool:
        grid = cat.Physical(*SETTINGS[1],pool)
        # One scalar per unmatched candidate. Neither independent projection has access to it.
        extra = transfer(grid,[left[i]["r"] for i in missing])
        methods = {"seed":lambda:project(grid,538183),"fine":lambda:finer(grid)}
        reruns = {}
        for key in (list(methods) if args.write else reversed(methods)):
            reruns[key] = refined(grid,methods[key]())
            print(key,len(reruns[key]["accepted"]),flush=True)
    scalar = panel["scalar"]["accepted"]
    candidates = dict(original=right,transfer=right+extra["accepted"],
                      **{k:v["accepted"] for k,v in reruns.items()})
    results = {k:compare(left,rows,scalar,pairs) for k,rows in candidates.items()}
    require(results["original"]["covered"]==panel["covered"],"Original coverage")
    evidence = {str(i):dict(r=left[i]["r"],**{k:locate(left[i]["r"],v["proposals"])
                for k,v in dict(original=second,**reruns).items()}) for i in missing}
    for k,r in results.items():
        print(k,"coverage",r["covered"],"lost",r["lost"],"gained",r["gained"],"flags",r["flags"])
    print("Distance in windows",{i:v["original"]["windows"] for i,v in evidence.items()})
    finish("pencil.json",src,args.write,missing=missing,transfer=extra,reruns=reruns,
           evidence=evidence,results=results,scope="Post-panel comparison. Does not replace the original catalogue.")


if __name__=="__main__":
    run(options(__doc__))

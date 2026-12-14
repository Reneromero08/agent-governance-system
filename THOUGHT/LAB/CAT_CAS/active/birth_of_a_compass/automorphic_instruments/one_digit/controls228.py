"""Post hoc matched-count controls separating aperture from the joint estimator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh controls228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
import numpy as np

from joint228 import PACKETS,P,Q,HIGH,estimate,operators,window
from peel227 import HERE,SCALE,digest,encoded,need,mode,save,overtones

CASES = ((132,5),(66,10),(132,10))


def collect(A,m,readings):
    w = window(A,m)
    t = np.arange(len(w))*2*np.pi/A
    cos = np.cos(np.outer(np.log(Q),t))
    z = 2*np.array(Q)**1.4
    z[0] = 1
    mat = z[:,None]*cos*w
    # Independent construction of the finite response via direct dot products.
    gram = mat@(cos/(np.array(Q)**1.4)[:,None]).T
    v = np.array([Q[j]**k for j,k in HIGH])
    F = mat@(np.cos(np.outer(np.log(v),t))/(v**1.4)[:,None]).T
    radius = np.array(Q)**(7/64)
    exact = (np.linalg.solve(gram,mat),np.linalg.solve(gram,F),radius+1/radius)
    noedge = slice(0,len(P)+1)
    small = gram[noedge,noedge]
    inner = (np.linalg.solve(small,mat[noedge]),np.linalg.solve(small,F[noedge]),
             exact[2][noedge])
    result = []
    for label,items in readings.items():
        y = items[::132//A][:len(w)]
        x = mat@y
        peeled = mat@(y-overtones(t,x[1:]))
        peeled[:5] = x[:5]
        allq = estimate(y,exact)
        base = estimate(y,inner)
        result.append(dict(four=peeled[1:len(P)+1],no_edge=base["joint"],**allq))
    return result,float(np.linalg.cond(gram))


def run(write):
    files = ("controls228.py","joint228.py","hecke228.json","joint228.json",*PACKETS)
    src = {n:digest((HERE/n).read_bytes()) for n in files}
    ref = json.loads((HERE/"hecke228.json").read_bytes())["rows"]
    rows = {n:np.array([int(x)/SCALE for x in (HERE/n).read_text().splitlines()]) for n in PACKETS}
    truth = np.array([[v/10**18 for v in r["values"]] for r in ref])
    out = []
    for a,m in CASES:
        result,cond = collect(a,m,rows)
        arms = {}
        for key in result[0]:
            x = np.array([v[key] for v in result])
            delta = abs(x-truth)
            need(np.all(np.isfinite(delta)),"Invalid readout")
            arms[key] = dict(peak=float(np.max(delta)),misses=int(np.sum(delta>.03)),
                             at127=float(np.max(delta[:,P.index(127)])))
        if a==66:
            pred = json.loads((HERE/"joint228.json").read_bytes())
            for name,v in zip(PACKETS,result,strict=True):
                expected = np.array(pred["rows"][name]["short"]["joint"],dtype=float)
                need(max(abs(v["joint"]-expected))<1e-9,"Independent solve")
        print(a,m,cond,[(k,round(v["peak"],8),v["misses"]) for k,v in arms.items()])
        out.append(dict(period=a,m=m,count=3*a*m-2,stride=132//a,condition=cond,arms=arms))
    save("controls228.json",encoded(dict(inputs=src,rows=out)),write)


if __name__=="__main__":
    run(mode())

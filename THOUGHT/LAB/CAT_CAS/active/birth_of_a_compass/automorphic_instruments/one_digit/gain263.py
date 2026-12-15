"""Propose zero-gain prices and adverse directions before opening the measurement column.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gain263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from warnings import catch_warnings,simplefilter
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from grade254 import load
from sites262 import Frame
from double261 import H,N
from peel227 import need,lock,digest,save,encoded,mode

D = 10**12
SRC = ("GAIN263.md","PLAN263.md","gain263.py","sites262.py","offer262.py",
       "double261.py","cut262.json","rays262.json","grade254.py","peel227.py")


def propose(c,design,prior,ids):
    grid = design[ids]
    n = len(c)
    active = np.array([i in prior or len(ids)<512 for i in ids])
    rank = abs(grid[:,:n]@c)
    log = []
    for step in range(50):
        if len(ids)>=512:
            rank[active] = -1
            add = np.argsort(-rank,kind="stable")[:96 if step else 128]
            active[add] = True
        selected = np.flatnonzero(active)
        A = grid[selected]
        with catch_warnings():
            simplefilter("ignore",OptimizeWarning)
            ans = linprog(-np.r_[c,0.],A_ub=np.vstack((A,-A)),b_ub=np.ones(2*len(A)),
                          bounds=[(-1,1)]*n+[(None,None)],method="highs-ipm",
                          options=dict(threads=1,parallel=False,
                                       primal_feasibility_tolerance=1e-9,
                                       dual_feasibility_tolerance=1e-9))
        need(ans.success,str(ans.message))
        rank = abs(grid@ans.x)
        missing = int(np.sum(rank>1+1e-8))
        log.append([len(A),missing])
        if not missing:
            break
    need(not missing,"Row separation")
    m,p = np.split(ans.ineqlin.marginals,2)
    signs = [[int(ids[j]),round(float(d)*D)] for j,d in zip(selected,p-m,strict=True)
             if round(float(d)*D)]
    boxes = [[-i-1,round(float(d)*D)] for i,d in
             enumerate(-ans.lower.marginals[:-1]-ans.upper.marginals[:-1])
             if round(float(d)*D)]
    largest = max(range(len(signs)),key=lambda j:abs(signs[j][1]))
    offset = sum(y for j,y in signs)
    signs[largest][1] -= offset
    need(sum(y for j,y in signs)==0 and all(y for j,y in signs),"Gain")
    return dict(rows=signs,boxes=boxes,offset=offset,progress=log,
                proposal=[round(float(x)*D) for x in ans.x])


def run():
    prior = load("rays262.json")["quotes"]
    old = load("cut262.json")
    ids = old["schedule"]
    need(len(ids)==384 and len(prior)==10,"Prior")
    offset = [sum(y for j,y in prior[k]["dual"]) for k in old["summary"]["axes"]]
    need(all(offset),"Unpriced offset control")
    f = Frame()
    sites = np.arange(N)*float(H)
    all_phase = np.exp(-1j*sites[:,None]*np.array([float(f.f[m]) for m in f.base]))
    baseline = all_phase@np.array([complex(t) for t in f.base.values()])
    phi = np.exp(-1j*sites[:,None]*np.array([float(f.f[p]) for p in f.ps]))
    design = np.column_stack(((phi/baseline[:,None]).real,np.ones(N)))
    results = []
    for index in (ids,list(range(N))):
        bank = []
        for k,t in enumerate(prior):
            price = np.array([float(x) for x in f.price(k)])
            r = propose(price,design,{j for j,y in t["dual"]},index)
            bank.append(r)
            print("Sites",len(index),"axis",k,"support",len(r["rows"]),len(r["boxes"]),
                  "passes",len(r["progress"]),flush=True)
        results.append(dict(count=len(index),quotes=bank))
    return dict(arms=results,unit=D,offset_control=offset,primes=f.ps)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("gain263.json",encoded(dict(inputs=src,**run())),write)

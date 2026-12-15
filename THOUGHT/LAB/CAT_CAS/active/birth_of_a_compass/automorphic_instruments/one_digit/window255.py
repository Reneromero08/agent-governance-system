"""Replay the Wave 35B beta-six suggestion after the blind grade at norm 53.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh window255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from pathlib import Path
import json
import numpy as np

from spacing255 import N, UNIT, MENU, R, X, P, U, previous, quant, convert
from guard254 import metrics, M, T
from selector255 import selection
from transfer252 import read, root, discover
from grade252 import score
from collect255 import signs, disturb, GRIDS
from peel227 import lock, need, save, mode, digest, encoded


def window():
    w = np.kaiser(2*N-1,6)[N-1:]
    w[0] *= .5
    return np.sqrt(w)


def full(step):
    # Same four fitted ratios and support as the frozen study, with
    # Wave 35B's relative cutoff. Use the local decoder and rounding.
    w = window()
    mat = np.cos(np.outer(np.arange(N)*step,.5*np.log(X)))
    inverse = np.linalg.pinv(mat*w[:,None],rcond=1e-10)*w
    inverse -= inverse.mean(axis=1)[:,None]
    return convert(tuple(quant(inverse[list(X).index(r)]*r**2) for r in R))


def added():
    # Reproduce just the three new candidates of guard254.choose().
    # Compare their exact display scores to the committed beta menu.
    w = window()
    trials = []
    for end in (64,76,96):
        y = np.arange(64.2,end,.4)
        H = np.column_stack((M,np.cos(np.outer(T,np.log(y)))))
        u,d,v = np.linalg.svd(w[:,None]*H,full_matrices=False)
        j = int(np.flatnonzero(X==P)[0])
        g = np.cumsum(((v[:,j]/d)[:,None]*u.T*w*P**2)[d/d[0]>=1e-11],axis=0)
        g -= g.mean(axis=1)[:,None]
        i = int(np.argmin(metrics(g,P)[:,3]))
        row = quant(g[i])
        scores = [round(float(x)*U) for x in metrics(np.array([row],float)/UNIT,P)[0]]
        trials.append((scores[3],end,i+1,row))
    return trials


def trial(reader,tapes,refs):
    rows,bias = reader
    need(all(len(w)==N and sum(w)==0 for w in rows),"Gain")
    h,k,l = discover(P,64)
    def point(x):
        S,Q,H,G = [read(w,x,b) for w,b in zip(rows,bias,strict=True)]
        if 2*Q<=S*S:
            return None
        gap = root(2*Q-S*S)[0]
        return [round(((G-l*S*H/h)/k+t*gap*H/h)*U/2) for t in (1,-1)]
    records = []
    for i,(x,r) in enumerate(zip(tapes,refs,strict=True)):
        pilot = disturb(x,signs("pilot/"+str(i)),0)
        masks = [[s if t>=0 else -s for t in rows[j]] for j in (1,3) for s in (1,-1)]
        cases = [x,pilot]+[disturb(x,v,0) for v in masks]
        records.append([score(point(t),r) for t in cases])
    def count(seq):
        return sum(all(r[j]["state"]=="pass" for j in seq) for r in records)
    return dict(reader=digest(encoded(reader)),passes=[count([j]) for j in range(6)],
                jointly=count(range(6)),clean_failures=[i for i,r in enumerate(records)
                    if r[0]["state"]!="pass"],worst_clean=max(r[0].get("worst",0) for r in records),
                l1=[sum(map(abs,w)) for w in rows],records=records)


def run():
    terms,original = previous()
    before = original["chosen"]
    extra = added()
    chosen,end,rank,g = min(extra)
    base,offsets = terms
    r = json.loads(lock("grades255.json"))["rows"][:76]
    need([row["id"] for row in r]==list(range(76)),"Order")
    tests = {}
    TARGET = [t["ref"] for t in r]
    for name,step in [("old",.5),("selected",MENU["quarter"])]:
        tapes = [list(map(int,line.split())) for line in lock(GRIDS[name]).splitlines()]
        need(len(tapes)==76 and all(len(row)==N for row in tapes),"Scope")
        readers = dict(frozen=selection()[1][name],six=full(step))
        if name=="old":
            readers["guard6"] = ((*base[:3],g),offsets)
        for key,reader in readers.items():
            out = trial(reader,tapes,TARGET)
            tests[name+"_"+key] = out
            print(name,key,out["passes"],out["jointly"],out["worst_clean"]/U)
    need(tests["selected_frozen"]["clean_failures"]==[48,57],"Frozen drift")
    print("Original and extra",before["ticks"][3]/U,chosen/U,end,rank)
    return dict(scale=U,weight_scale=UNIT,previous=before,added=[v[:3] for v in extra],
                switch=chosen<before["ticks"][3],order=["clean","random","+Q","-Q","+G","-G"],
                tests=tests)


if __name__=="__main__":
    write = mode()
    data = run()
    pins = {f:digest(lock(f)) for f in ("guard254.py","spacing255.py","selector255.py",
            "collect255.py","transfer252.py","grade252.py","grades255.json",
            GRIDS["old"],GRIDS["selected"])}
    pins["window255.py"] = digest(Path(__file__).read_bytes())
    save("window255.json",encoded(dict(inputs=pins,**data)),write)

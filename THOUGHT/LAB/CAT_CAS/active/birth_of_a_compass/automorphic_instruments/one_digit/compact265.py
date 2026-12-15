"""Find low-energy and low-peak pairs that hide on whole sets of times.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh compact265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from attacks264 import model,small,point,WANTED,GRID,N
from grade254 import load,check
from peel227 import lock,need,digest,encoded,mode,save

SRC = ("PLAN265.md","compact265.py","attacks264.py","prices264.py","angle264.json",
       "counter264.json","reuse264.json","sites262.py","double261.py","peel227.py","grade254.py")
ANGLES = (0,16,240,32,224,3)


def energy(A,c,allowed):
    # x0 is the least norm vector at prescribed displacement.
    # Penalize the scaled intercept as one more coordinate.
    b = np.r_[c,0.]
    x0 = b*(WANTED/(b@b))
    x = x0.copy()
    M = A[sorted(allowed)]
    rows = np.vstack((M,np.eye(len(b))[:-1]))
    use = []
    log = []
    status = "incomplete"
    for step in range(24):
        y = rows@x
        idx = np.argsort(-abs(y),kind="stable")
        if abs(y[idx[0]])<=1+2e-6:
            need(abs(b@x-WANTED)<1e-6,"Displacement")
            status = "proposed"
            break
        chosen = [(int(i),1 if y[i]>0 else -1) for i in idx if abs(y[i])>1+2e-6]
        add = [p for p in chosen if p not in use][:64]
        if not add:
            status = "stall"
            break
        use.extend(add)
        J = np.stack([s*rows[i] for i,s in use])
        # Solve min 1/2 ||P J^T l||^2 - (J x0 - 1)^T l
        # for l >= 0. P orthogonally removes the objective.
        B = J-np.outer((J@b)/(b@b),b)
        rhs = J@x0-1
        G = B@B.T
        def loss(v):
            w = G@v
            return v@(w/2-rhs),w-rhs
        sol = minimize(loss,np.zeros(len(use)),jac=True,method="L-BFGS-B",
                       bounds=[(0,None)]*len(use),
                       options=dict(ftol=1e-14,gtol=1e-10,maxiter=800,maxcor=16))
        log.append([len(use),int(sol.status),int(sol.nit)])
        x = x0-B.T@sol.x
        if not np.all(np.isfinite(x)) or max(abs(x))>10:
            status = "unstable"
            break
    return (x if status=="proposed" else None),dict(status=status,log=log)


def setup():
    A,co = model()
    objectives = {k:co[0]*np.cos(np.pi*k/256)+co[8]*np.sin(np.pi*k/256) for k in ANGLES}
    t = load("angle264.json")["selected"]
    prices = t["rows"]+[w for k,w in t["extra"]]
    mass = {j:sum(F(abs(row[i]),sum(map(abs,row))) for row in prices)
            for i,j in enumerate(t["ids"])}
    need(len(mass)==103 and sum(mass.values())==6,"Reference prices")
    return A,objectives,mass


def run():
    A,obj,mass = setup()
    all_rows,cache = [],{}
    def propose(P,method):
        key = tuple(sorted(P)),method
        if key in cache:
            return cache[key]
        choices = []
        for k,c in obj.items():
            if method=="energy":
                x,status = energy(A,c,P)
            else:
                x = small(A,c,P)
                status = dict(status="proposed" if x is not None else "no candidate")
            i = len(all_rows)
            report = dict(i=i,method=method,k=k,grant=digest(encoded(key[0])),
                          size=len(P),**status)
            all_rows.append(report)
            if x is None:
                continue
            q = point(A,k,x)
            s = q.pop("exception")
            if (not s or not P.isdisjoint(s) or max(map(abs,q["point"][:-1]))>GRID or
                abs(q["point"][-1])>143*GRID):
                report.update(status="failed rounded guard")
                continue
            cost = sum((mass.get(j,0) for j in s),F())
            report.update(q=q,count=len(s),debit=str(cost))
            choices.append((len(s),cost,i,s))
        cache[key] = choices
        return choices

    cold = set(load("reuse264.json")["summary"]["answer"])
    test = {}
    for method in ("old","energy"):
        choices = propose(cold,method)
        test[method] = min((m,i) for m,y,i,s in choices) if choices else None
    print("Six-list proposals",test,flush=True)
    arms = []
    for rank in ("size","mass"):
        for enriched in (False,True):
            P,trace = set(),[]
            for depth in range(16):
                opts = propose(P,"old")+(propose(P,"energy") if enriched else [])
                if not opts:
                    break
                def criterion(r):
                    n,y,i,_ = r
                    return (y,n,i) if rank=="mass" else (n,i)
                n,y,i,s = min(opts,key=criterion)
                trace.append(dict(id=i,count=n,candidates=[v[2] for v in opts]))
                P.update(s)
            arms.append(dict(rank=rank,enriched=enriched,trace=trace,grants=len(P)))
            print(rank,enriched,[t["count"] for t in trace],flush=True)
    return dict(six=test,arms=arms,trials=all_rows,grid=GRID,angles=ANGLES,
                summary=dict(solves=len(all_rows),counts=Counter(r["status"] for r in all_rows)))


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("compact265.json",encoded(dict(inputs=src,**run())),write)

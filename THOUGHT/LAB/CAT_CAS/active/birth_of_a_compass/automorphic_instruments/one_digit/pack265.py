"""Use the smallest fractional cover to seek unseen adverse wave pairs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pack265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from collections import Counter
from warnings import catch_warnings,simplefilter
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from compact265 import energy,point,setup,ANGLES,N,GRID
from judge265 import Frame,integer,old_masks,mask,SRC as BASE
from grade254 import load,check
from peel227 import lock,need,encoded,digest,save,mode

S = 10**8
SRC = BASE+("PACK265.md","pack265.py","judge265.json","tree264.json","angle264.json")


def starter(A):
    c = load("compact265.json")
    verified = load("judge265.json")
    check(verified["inputs"])
    old = old_masks(A)
    out = {}
    for i,s in enumerate(old):
        out.setdefault(tuple(s),["base",i])
    for i,test in verified["proofs"].items():
        if test["ok"]:
            v = c["trials"][int(i)]["q"]["point"]
            r = mask(A,v)
            need(digest(encoded(r))==test["mask"],"Prior")
            out.setdefault(tuple(r),["compact",int(i)])
    return out


def charges(groups,y,x):
    load = [0]*N
    cover = []
    for r,w in zip(groups,y,strict=True):
        need(type(w)==int and w>=0,"Nonnegative")
        for j in r:
            load[j] += w
        cover.append(sum(x.get(j,0) for j in r))
    Q,L,H,V = sum(y),max(load),sum(x.values()),min(cover)
    need(0<L and 0<V and Q*V<=L*H,"Weak duality")
    return dict(total=Q,peak=L,lower=str(F(Q,L)),necessary=(Q+L-1)//L,
                price=H,min_cover=V,upper=str(F(H,V)))


def price(groups,warm=()):
    # Restricted dual, checked on every time before acceptance.
    matrix = np.zeros((len(groups),N),dtype=np.uint8)
    for i,r in enumerate(groups):
        matrix[i,list(r)] = 1
    cols = set(warm)|{r[0] for r in groups}
    attempts = []
    for _ in range(64):
        ids = sorted(cols)
        with catch_warnings():
            simplefilter("ignore",OptimizeWarning)
            for solver in ("highs-ds","highs-ipm"):
                sol = linprog(-np.ones(len(groups)),A_ub=matrix[:,ids].T,
                              b_ub=np.ones(len(ids)),method=solver,
                              options=dict(threads=1,parallel=False))
                if sol.success:
                    break
                attempts.append([solver,sol.message])
        need(sol.success,"Price LP "+str(attempts))
        # Float only for proposal and selection.
        cost = sol.x@matrix
        if cost.max()<=1.000001:
            y = [max(0,round(v*S)) for v in sol.x]
            x = {j:round(v*S) for j,v in zip(ids,-sol.ineqlin.marginals,strict=True)
                 if round(v*S)>0}
            receipt = charges(groups,y,x)
            data = dict(ledger=receipt,y=[[i,v] for i,v in enumerate(y) if v],
                        x=sorted(x.items()),loops=_+1,cols=len(ids),issues=attempts)
            return data,x
        add = [int(j) for j in np.argsort(-cost,kind="stable")[:80] if cost[j]>1.000001]
        need(any(j not in cols for j in add),"No progress")
        cols.update(add)
    raise ValueError("Separation cap")


def candidate(A,T,c,P,k):
    x,log = energy(A,c,P)
    if x is None:
        return log,()
    q = point(A,k,x)
    q.pop("exception")
    v = q["point"]
    if max(map(abs,v[:-1]))>GRID or abs(v[-1])>143*GRID:
        return dict(log,status="range"),()
    r = tuple(mask(T,v))
    if not r or not P.isdisjoint(r):
        return dict(log,status="guard"),()
    return dict(log,q=q,size=len(r),mask=digest(encoded(r))),r


def run():
    T = integer(Frame())
    A,obj,warm = setup()
    init = starter(T)
    before,_ = price(init,warm)
    rng,blank = np.random.default_rng(265031),np.random.default_rng(265047)
    print("Starting bank",len(init),before["ledger"],flush=True)
    active,control = init.copy(),init.copy()
    plan = before
    logs,trials = [],[]
    misses = 0
    def propose(bank,P,k,arm,x):
        item,r = candidate(A,T,obj[k],P,k)
        price = sum(x.get(j,0) for j in r)
        added = bool(r and r not in bank and price<S)
        if added:
            bank[r] = [arm,len(trials)]
        trials.append(dict(i=len(trials),arm=arm,guard=sorted(P),k=k,added=added,
                           price=price,**item))
    for step in range(48):
        x = dict(plan["x"])
        order = sorted(x,key=lambda j:(-x[j],j))
        prob = np.array([x[j] for j in order],dtype=float)
        n = len(order)
        count = len(active)
        k = ANGLES[step%len(ANGLES)]
        requests = [(order,t) for t in (0,3,k)]
        requests += [(order[:max(1,n//2)],t) for t in (0,k)]
        for frac,t in zip((.75,.5,.25),(3,k,0),strict=True):
            batch = rng.choice(order,size=max(1,round(frac*n)),replace=False,p=prob/prob.sum())
            requests.append((list(map(int,batch)),t))
        for visits,j in requests:
            P = set(visits)
            propose(active,P,j,"active",x)
            # Same admission rule, scored against the same current x.
            U = set(map(int,blank.choice(N,size=len(P),replace=False)))
            propose(control,U,j,"uniform",x)
        plan,_ = price(active,warm)
        logs.append(dict(n=len(active),step=step,**plan))
        misses = misses+1 if len(active)==count else 0
        print(step,len(active),len(control),n,plan["ledger"]["lower"],flush=True)
        if misses>=3:
            break
    other,_ = price(control,warm)
    arms = {key:dict(before=before,refs=list(bank.values()),final=data)
            for key,bank,data in (("active",active,plan),("uniform",control,other))}
    return dict(arms=arms,trace=logs,trials=trials,initial=len(init),scale=S,
                summary=dict(steps=len(logs),attempts=len(trials),
                             statuses=Counter(t["status"] for t in trials)))


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("pack265.json",encoded(dict(inputs=src,**run())),write)

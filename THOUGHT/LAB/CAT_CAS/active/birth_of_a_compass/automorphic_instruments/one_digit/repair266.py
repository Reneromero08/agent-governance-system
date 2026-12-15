"""Design universal additive corrections for arbitrary observation lists.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh repair266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from warnings import catch_warnings,simplefilter
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from flint import arb
from angle264 import objective
from judge265 import Frame,integer,GRID,SAFE
from grade254 import load
from peel227 import mode,save,encoded,need,digest,lock

SRC = tuple("""
PLAN266.md repair266.py BASIS264.md DUAL263.md angle264.py prices264.py
double261.py double261.json grade254.py peel227.py wall264.py wall264.json
sites262.py cut262.py judge265.py gain263.json swap265.json
""".split())
N,D = 10240,GRID
H = D*D*4386//10000
B,a = H/(D*D),SAFE/(D*D)
K = 3


def setup(k):
    f = Frame()
    A = np.c_[integer(f),np.full(N,D,dtype=np.int64)]
    c = np.asarray([int((x*D+arb(1)/2).floor().unique_fmpz()) for x in objective(f,k)]+[0],
                   dtype=np.int64)
    need(np.sum(abs(c))<100*D,"Objective domain")
    return A,c


def run_lp(g,G,U,cost,active,normal=False,strict=False):
    # Solve restricted problems, then check all missing rows. A
    # provisional radius cap keeps the relaxed problems bounded.
    box = np.c_[np.vstack((np.eye(139),-np.eye(139))),np.zeros(278),-np.ones(278)]
    ids = set(active)
    log = []
    issues = []
    for _ in range(40):
        I = sorted(ids)
        P = G[I]
        M = np.vstack((np.c_[P,-a*np.ones(len(I))],np.c_[-P,-a*np.ones(len(I))],box))
        rhs = np.r_[U[0,I],U[1,I],np.zeros(278)]
        eq = dict(A_eq=np.array([np.r_[-g,B]]),b_eq=[1]) if normal else {}
        limits = [(None,None)]*140+([(1,1)] if strict else [(0,2048)])
        with catch_warnings():
            simplefilter("ignore",OptimizeWarning)
            for method,eps in (("highs-ipm",1e-8),("highs-ds",1e-8),("highs-ipm",1e-7)):
                r = linprog(-cost,A_ub=M,b_ub=rhs,bounds=limits,method=method,
                    options=dict(threads=1,parallel=False,primal_feasibility_tolerance=eps,
                                 dual_feasibility_tolerance=eps),**eq)
                if r.success:
                    break
                issues.append([method,str(eps),str(r.message)])
            if not r.success:
                break
        gap = G@r.x[:-1]
        bad = np.maximum(gap-U[0],-gap-U[1])-a*r.x[-1]
        bad[I] = -1
        q = np.flatnonzero(bad>2e-7)
        log.append([len(I),len(q)])
        if not len(q):
            prices = -r.ineqlin.marginals[:2*len(I)].reshape((2,len(I)))
            rank = [(float(w*U[h,j]),j,h) for h in range(2) for j,w in zip(I,prices[h])
                    if w>1e-9]
            return r.x,sorted(rank,reverse=True),dict(log=log,issues=issues)
        ids.update(map(int,q[np.argsort(-bad[q],kind="stable")[:96]]))
    return None,[],dict(log=log,issues=issues,refused=True)


def safe(solution,A,c):
    if solution is None or solution[-1]<=0:
        return None
    y = solution[:-1]/solution[-1]
    for scale in (.999998,.99998,.9998,.998):
        v = np.rint(y*(scale*D)).astype(np.int64)
        if np.max(abs(v[:-1]))>D or abs(int(v[-1]))>143*D:
            continue
        if np.max(abs(A@v))<=SAFE and int(c@v)<H:
            return v
    return None


class Designer:
    def __init__(self,k=K):
        self.A,self.c = setup(k)
        self.G = self.A/D
        self.g = self.c/D
        self.warm = set(load("swap265.json")["selected"]["ids"])
        self.warm.update(j for j,v in load("gain263.json")["arms"][-1]["quotes"][0]["rows"])
        self.zero = np.zeros((2,N))

    def propose(self,target):
        if target is None:
            x,_,stat = run_lp(self.g,self.G,self.zero,np.r_[self.g,0],self.warm,strict=True)
        else:
            j,h = target
            cost = np.r_[(2*h-1)*self.G[j],a]
            x,_,stat = run_lp(self.g,self.G,self.zero,cost,self.warm|{j},normal=True)
        w = safe(x,self.A,self.c)
        return dict(stat,site=target,point=None if w is None else w.tolist())

    def capacity(self,points):
        U = self.zero.copy()
        for r in points:
            if r["point"] is not None:
                v = np.asarray(r["point"],dtype=np.int64)
                t = self.A@v
                U = np.maximum(U,np.stack((SAFE-t,SAFE+t))/(H-int(self.c@v)))
        return U

    def budget(self,points):
        U = self.capacity(points)
        sol,rank,stat = run_lp(self.g,self.G,U,np.r_[self.g,-B],self.warm)
        need(sol is not None and sol[-1]>0,"Main proposal")
        x = sol[:-1]/sol[-1]
        q = np.rint(np.clip(x,-143,143)*D).astype(np.int64)
        q[:-1] = q[:-1].clip(-D,D)
        z = self.A@q
        cost = int(self.c@q)-H
        violations = np.stack((z-SAFE,-z-SAFE))
        need(cost>0 and violations.max()>0,"Positive overshoot")
        ratio = float(np.min((cost*U[violations>0])/violations[violations>0]))
        sites = [[j,h] for _,j,h in rank]
        print("Pool",len(points),"credit",round(ratio,7),"contacts",len(sites),flush=True)
        return dict(stat,q=q.tolist(),budget=round(ratio*D),sites=sites,used=len(points))


def run():
    m = Designer()
    h = digest(m.A.tobytes())
    rng = np.random.default_rng(266017)
    start = [dict(point=[0]*140)]
    low = m.budget(start)
    start.append(m.propose(None))
    base = m.budget(start)
    paths = {}
    for name in ("feedback","uniform"):
        old = set()
        points = start.copy()
        curve = [base]
        for _ in range(4):
            new = []
            if name=="feedback":
                for j,k in curve[-1]["sites"]:
                    if (j,k) not in old:
                        new.append((j,k))
                        if len(new)==16:
                            break
            else:
                while len(new)<len(paths["feedback"]["curve"][len(curve)]["batch"]):
                    x = (int(rng.integers(N)),int(rng.integers(2)))
                    if x not in old and x not in new:
                        new.append(x)
            old.update(new)
            points += [m.propose(z) for z in new]
            curve.append(dict(batch=new,**m.budget(points)))
        paths[name] = dict(curve=curve,points=points)
    need(h==digest(m.A.tobytes()),"Restoration")
    return dict(start=low,paths=paths,angle=K,rows=h,objective=m.c.tolist())


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("repair266.json",encoded(dict(inputs=src,**run())),write)

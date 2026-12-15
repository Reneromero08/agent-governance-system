"""Find wave changes with disjoint sets of exceptional times and challenge two failed schedules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh attacks264.py --check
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
from prices264 import Family,incumbent,C,E,TARGET,UNIT
from double261 import H,N
from peel227 import need,save,lock,digest,mode,encoded

SRC = ("attacks264.py","WALL264.md","PLAN264.md","prices264.py","refit264.json","opt263.json",
       "gain263.json","sites262.py","double261.py","offer262.py","grade254.py","peel227.py")
GRID = 10**8
WANTED = TARGET/UNIT/(2*float(E)*C)+.0005


def model():
    f = Family().f
    times = np.arange(N)*float(H)
    def phases(m):
        return np.exp(-1j*times[:,None]*np.array([float(f.f[p]) for p in m]))
    g = phases(f.base)@np.array([complex(t) for t in f.base.values()])
    design = np.column_stack(((phases(f.ps)/g[:,None]).real,np.ones(N)))
    a,b = [np.array([float(t) for t in f.price(k)]) for k in [0,4]]
    return design,np.array([a*np.cos(k*np.pi/16)+b*np.sin(k*np.pi/16) for k in range(16)])


def lp(c,m,r,limits):
    with catch_warnings():
        simplefilter("ignore",OptimizeWarning)
        sol = linprog(c,A_ub=m,b_ub=r,bounds=limits,method="highs-ipm",
                      options=dict(threads=1,parallel=False,primal_feasibility_tolerance=1e-9,
                                   dual_feasibility_tolerance=1e-9))
    return sol


def maximize(A,c,allowed):
    M = A[allowed]
    sol = lp(-np.r_[c,0.],np.vstack((M,-M)),np.ones(2*len(M)),
             [(-1,1)]*len(c)+[(None,None)])
    need(sol.success,"Maximize")
    return sol.x


def small(A,c,allowed):
    # Minimize the prime displacement infinity norm at a fixed
    # response. Add violated hard rows in batches.
    n = len(c)
    B = np.c_[np.eye(n),np.zeros(n)]
    box = np.c_[np.vstack((B,-B)),-np.ones(2*n)]
    active = set()
    for step in range(24):
        M = A[sorted(active)]
        price = np.r_[-c,0.,0.]
        mat = np.vstack((box,np.c_[np.vstack((M,-M)),np.zeros(2*len(M))],price))
        rhs = np.r_[np.zeros(2*n),np.ones(2*len(M)),-WANTED]
        sol = lp(np.r_[np.zeros(n+1),1.],mat,rhs,[(-1,1)]*n+[(-1,1) if active else (0,0),(0,1)])
        if not sol.success:
            return None
        x = sol.x[:-1]
        order = abs(A@x)
        bad = [int(i) for i in np.argsort(-order,kind="stable") if order[i]>1+1e-8 and i in allowed]
        if not bad:
            return x
        active.update(bad[:200])
    return None


def point(A,u,v):
    vec = (np.rint(.99996*GRID*v)).astype(np.int64)
    vals = abs(A@(vec/GRID))
    R = np.flatnonzero(vals>1-.00002).tolist()
    return dict(exception=R,point=vec.tolist(),angle=u,
                peak=int(round(vals.max()*GRID)))


def adversary(A,obj,ids):
    log = []
    for k in [0,1,15,2,14,4,8,12,3,13,5,6,7,9,10,11]:
        v = maximize(A,obj[k],ids)
        scale = np.linalg.norm(obj[[0,8]]@v[:-1])
        log.append([k,round(scale*GRID)])
        if scale>WANTED:
            t = point(A,k,v)
            return dict(trace=log,candidate=t)
    return dict(trace=log,candidate=None)


def pack(A,obj):
    earlier = set()
    hits,log = [],[]
    for _ in range(32):
        choices = []
        for k in [0,1,15,2,14]:
            v = small(A,obj[k],earlier)
            if v is None:
                continue
            test = point(A,k,v)
            r = test["exception"]
            need(not earlier.intersection(r) and len(r)>0,"Path")
            choices.append((len(r),k,test))
            if k==0 and len(r)<12:
                break
        log.append([[size,k] for size,k,_ in choices])
        if not choices:
            break
        size,k,q = min(choices)
        earlier.update(q["exception"])
        print("Disjoint",len(hits)+1,"angle",k,"exceptions",size,flush=True)
        hits.append(q)
    return dict(proposals=hits,choices=log)


def run():
    A,obj = model()
    visits = load("refit264.json")["trace"]
    ids,_ = incumbent()
    for t in visits:
        ids = [j for j in ids if j not in t["dropped"]]
        if not t["passed"]:
            break
    need(len(ids)==135,"First refit failure")
    out = []
    for schedule in (list(range(128)),ids):
        result = adversary(A,obj,schedule)
        print("Oppose",len(schedule),result["trace"],flush=True)
        out.append(dict(ids=schedule,**result))
    groups = pack(A,obj)
    print("Initial disjoint proposals",len(groups["proposals"]),flush=True)
    return dict(controls=out,pack=groups,grid=GRID)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("attacks264.json",encoded(dict(inputs=src,**run())),write)

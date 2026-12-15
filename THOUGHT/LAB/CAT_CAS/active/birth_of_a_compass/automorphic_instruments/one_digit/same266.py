"""Search for one shift at which no sensor in the list is redundant.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh same266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from flint import arb,acb
from attacks264 import lp
from joint266 import kernel,Family,objective,E,C
from grade254 import load,check
from peel227 import save,mode,need,digest,encoded,lock
import numpy as np

SRC = tuple("""
SAME266.md same266.py omit266.json drop266.json limit266.json turn266.json
pin266.py joint266.py attacks264.py prices264.py angle264.py sites262.py
pick266.json double261.py grade254.py peel227.py
""".split())
S = 10**12
UNIT = 2*C*float(E)*10**6
LIMIT = .999991
SPECIAL = 7513
K = {14:96,36:160}


def setup(ids):
    m = Family()
    m.extend(ids)
    A = np.array([m.mat[j] for j in ids])
    H = np.array([[complex(x) for x in row] for row in kernel(m.f)])
    planes = {}
    for k in (3,96,160):
        r = complex(acb(0,-arb.pi()*k/256).exp())
        c = np.array([float(x) for x in objective(m.f,k)])
        planes[k] = c,np.real(r*H)
    return A,planes


def center(A,cap,slope,cuts):
    # Minimize the largest reading change plus an expensive
    # nonnegative relaxation for the provisional cuts.
    a = np.vstack([A,-A])
    g = np.c_[a,-np.ones(len(a)),np.zeros(len(a))]
    gain = sum(cap*abs(slope))
    M = [*g,np.r_[-slope,0.,0.]]
    r = [*np.zeros(len(g)),-.625*gain]
    for v,b in cuts:
        M.append(np.r_[-v,0.,-1.])
        r.append(b-62.03)
    sol = lp(np.r_[np.zeros(len(cap)),1.,1000.],np.array(M),np.array(r),
             [(-x,x) for x in cap]+[(0,None),(0,None)])
    if not sol.success:
        return None,sol.message
    return sol.x[:-2],None


def trial(A,planes,ids,center0,special,calls):
    shift = np.rint(center0*S).astype(np.int64)
    m = shift/S
    ref = A@m
    rows,cuts = [],[]
    sizes = []
    for idx,j in enumerate(ids):
        L = np.arange(len(ids))!=idx
        c,H = planes[K.get(j,3)]
        M = np.c_[A[L],np.ones(L.sum())]
        a = np.vstack([M,-M])
        y = ref[L]
        v = np.r_[y,-y]+LIMIT
        if j==SPECIAL:
            v0 = np.array([*special["half"],special["gain"]],dtype=np.int64)
            states = [np.r_[shift,0]+sign*v0 for sign in (1,-1)]
            need(np.max(np.abs(shift)+np.abs(v0[:-1]))<=S,"Center cap")
        else:
            grad = np.zeros(len(m))
            states = []
            for sign in (1,-1):
                calls[0] += 1
                sol = lp(-sign*np.r_[c,0.],a,v,[(-1,1)]*len(c)+[(None,None)])
                if not sol.success:
                    return None,[],[],sol.message
                states.append(np.rint(sol.x*S).astype(np.int64))
                grad -= sol.ineqlin.marginals@a[:,:-1]*UNIT/2
        for w in states:
            need(abs(w[:-1]).max()<=S and np.max(abs(M@(w/S)-y))<.9999911,"Tangent")
        u,z = (w[:-1]/S for w in states)
        mean,d = (u+z)/2,(u-z)/2
        value = UNIT*((c+H@mean)@d)
        if j!=SPECIAL and value<62.03:
            cuts.append((grad,value-grad@m))
        sizes.append(round(value*10**6))
        rows.append(dict(omit=j,sides=[w.tolist() for w in states]))
    return dict(shift=shift.tolist(),pairs=rows),cuts,sizes,None


def run():
    prev = load("limit266.json")
    check(prev["inputs"])
    p = load("omit266.json")
    need(prev["summary"]["common"]["open"]==[SPECIAL],"Exception")
    ids = p["ids"]
    A,planes = setup(ids)
    special = p["cases"][ids.index(SPECIAL)]
    init = np.array(special["mean"])/S
    cap = abs(init)
    slope = planes[3][1]@(np.array(special["half"])/S)*UNIT
    need(init@slope>=cap@abs(slope)-1e-10,"Anchored mean")
    log,cuts,failures = [],[],[]
    best,choice = -1,None
    seen = set()
    centers = 0
    calls = [0]
    for i in range(18):
        if i:
            centers += 1
            m,issue = center(A,cap,slope,cuts if i>1 else [])
            if issue:
                failures.append(issue)
                break
        else:
            m = .625*init
        key = digest(np.rint(m*S).astype("<i8").tobytes())
        if i>1 and key in seen:
            failures.append("Repeated center")
            break
        seen.add(key)
        pool,more,sizes,issue = trial(A,planes,ids,m,special,calls)
        if issue:
            failures.append(issue)
            break
        cuts.extend(more)
        row = dict(index=i,minimum=min(sizes),below=sum(x<=62025793 for x in sizes),
                   many=len(cuts),worst=ids[sizes.index(min(sizes))])
        print("Center",row,flush=True)
        log.append(dict(row,center=pool["shift"],predicted=sizes))
        if row["minimum"]>best:
            best,choice,winner = row["minimum"],pool,i
        if i and best>=62026800:
            break
    need(choice is not None,"No proposals")
    return dict(ids=ids,unit=S,selected=choice,log=log,issues=failures,
                summary=dict(index=winner,minimum=best,centers=centers,lps=calls[0]))


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("same266.json",encoded(dict(inputs=src,**run())),write)

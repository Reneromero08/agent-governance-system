"""Resolve the operator from the forced eigenspaces. No residue dictionary.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
guard(["pairs","scale"],"mirrors")
def fit(data,scale):
    n,_,k=scale["hits"][0]
    r=len(data[0][0])
    basis=[]
    orth=[]
    tags=[]
    history=[]
    def add(v,e):
        if len(tags)==r:
            return
        u=[a.mid() for a in v]
        for _ in range(2):
            for w in orth:
                z=sum(a*b for a,b in zip(w,u))
                u=[(a-b*z).mid() for a,b in zip(u,w)]
        t=sum(a*a for a in u)
        if not t>R("1e-100"):
            return
        orth.append([(a/t.sqrt()).mid() for a in u])
        tags.append(e)
        basis.append(v)
    for j,(f,g) in enumerate(data,1):
        t=C(1,R(j)/5)
        a=[w*t**k for w in read(f,75)]
        b=read(g,75)
        for e in (1,-1):
            z=[x+e*y for x,y in zip(a,b)]
            add([w.real for w in z],e)
            add([w.imag for w in z],e)
        history.append([tags.count(1),tags.count(-1)])
        if len(tags)==r:
            break
    print("scale",n,"forced",history)
    if len(tags)!=r:
        return dict(abstain=True,history=history)
    P=Mat(basis).transpose()
    Q=Mat([[a*e for a in v] for v,e in zip(basis,tags)]).transpose()
    M=Q*P.inv()
    need(all(x.is_finite() for x in M.entries()),"inverse")
    need(M.overlaps(M.transpose()) and (M*M).contains(Mat([[int(i==j) for j in range(r)] for i in range(r)])),"reflection")
    err=max(x.rad() for x in M.entries())
    print("operator radius",err.str(5))
    return dict(N=n,k=k,history=history,tags=tags,det=P.det().str(8),
                matrix=[[x.str(58,more=True) for x in row] for row in M.tolist()])
save("mirrors",[fit(a,b) for a,b in zip(load("pairs"),load("scale"))])

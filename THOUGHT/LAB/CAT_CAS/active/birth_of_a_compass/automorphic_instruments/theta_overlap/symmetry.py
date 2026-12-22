"""Post-score orientation and duplication diagnostics. Geometry first, arithmetic check second.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compare incomplete spatial waves and complex gas across different arithmetic levels
OFF-FRAME: odd theta systems, calibrated norms, completed gas, signed coordinates, common spectral arguments
"""
from audit import sine,system
from learn import pivots
from data import *

def rank(M):
    u,v,_,_=pivots(M)
    if u:
        need(abs(restrict(M,u,v).det())>0,"minor")
    return len(u)

def inspect(r,labels,block,obs):
    d,mask=system(r,labels)
    n=len(block["free"])
    R=unpackmat(block["right"])
    P=arb_mat([[int(u==v) for v in range(1,r//2+1)] for u in labels])
    Y=R*openmat(obs)
    invisible=n-rank(restrict(Y,range(n),list(range(1,Y.ncols(),2))))
    # Independent coefficient check, before using any particular height.
    error=R*(sine(r,labels)-P)
    selfrows=[i for i in range(n) if maximum(row(error,i))<tol]
    positive=0
    if mask<2:
        small=sine(d,list(range(1,d//2+1)))
        # S^2=1 analytically. The trace is an integer.
        t=small.trace().unique_fmpz()
        need(t is not None,"signature")
        positive=(d//2+int(t))//2-1
    need(invisible==positive==n-rank(error),"orientation")
    return dict(mask=mask,level=r,count=n,neutral=positive,selected=selfrows)

def analyze():
    k=get("key")
    rel=get("relations")
    obs=get("training")
    out=[]
    for i,items in enumerate(rel):
        sets={}
        groups=[]
        for j,b in enumerate(items):
            if not b["free"]:
                continue
            r,labels=k["B"][j]
            g=inspect(r,labels,b,obs["B"][j])
            groups.append(g)
            sets[g["mask"]]=unpackmat(b["left"])
            if g["selected"]:
                q,A=k["A"][i]
                need(q==99 and r==275 and g["selected"]==[3],"one neutral row")
                # Three zero constraints on this row collapse to only two for
                # a self-reflecting solution. The fourth free coordinate fixes scale.
                names=[["A",A[p]//3] if p<len(A) else ["B",labels[p-len(A)]//5] for p in b["free"]]
                need(names==[["A",6],["A",12],["B",27],["B",24]],"exact pivot pattern")
        X,Y,Z=[sets[j] for j in range(3)]
        need(rank(stack(X,Y))==X.nrows()==Y.nrows(),"common subspaces")
        need(maximum(X*Z.transpose())<tol,"orthogonality")
        allrank=rank(stack(stack(X,Y),Z))
        need(allrank==X.nrows()+1,"span")
        out.append(dict(q=k["A"][i][0],unique=allrank,groups=groups))
    return out

if __name__=="__main__":
    ans=analyze()
    print(ans)
    record("symmetry",ans)

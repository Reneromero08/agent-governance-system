"""Look for a single common pair against any ordering of the same 29 sites.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from geometry import lp,split,witness,H,S,load,emit,pin,operator,supports,big,triples
import numpy as np


def search():
    rows,_=operator()
    A=np.array(rows,float)/S
    sets=load("geometry")["endings"]
    overlap=set.intersection(*(set(map(tuple,e["unresolved"])) for e in sets))
    pairs=sorted(overlap,key=lambda p:(big not in p,-len(set(supports[p[0]])|set(supports[p[1]])),p))
    for trial,(u,v) in enumerate(pairs,1):
        a,b=supports[u],supports[v]
        p,q=len(a),len(b)
        obj=np.r_[[int(i in b) for i in a],np.zeros(q),0.]
        m=np.zeros((60,p+q+1))
        m[0,:p]=1
        m[1,p:p+q]=1
        m[2:,:p]=A[:,a]
        m[2:,p:p+q]=-A[:,b]
        # Maximize the common interior radius while keeping foreign mass.
        cond=np.vstack([np.column_stack([-np.eye(p+q),np.ones(p+q)]),obj])
        fit=lp(np.r_[np.zeros(p+q),-1.],A_eq=m,b_eq=np.r_[1.,1.,np.zeros(58)],
               A_ub=cond,b_ub=np.r_[np.zeros(p+q),.99])
        if not fit.success or -fit.fun<1e-9:
            continue
        x,y=np.zeros(89),np.zeros(89)
        x[list(a)]=fit.x[:p]
        y[list(b)]=fit.x[p:p+q]
        hit=witness(split(x),split(y),rows,list(range(58)))
        if hit:
            print("full common",u,v,triples[u],triples[v],hit["gap"]/H,-fit.fun,flush=True)
            return dict(attempts=trial,pair=[u,v],**hit)
    print("no full interior witness")
    return dict(attempts=len(pairs))


if __name__=="__main__":
    emit("obstruction",dict(fork=pin("fork"),result=search()))

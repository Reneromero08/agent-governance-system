"""Dual bound on any signed change of field mass and legal primal witnesses.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from records import (S,E,H,U,groups,supports,triples,indices,require,operator,
                     emit,pin,load,big)
import numpy as np
from itertools import combinations_with_replacement
from scipy.optimize import linprog,OptimizeWarning
import warnings
from math import ceil
warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options.*")


def lp(c,**kw):
    return linprog(c,method="highs-ds",options={"threads":1,
                   "primal_feasibility_tolerance":1e-9,
                   "dual_feasibility_tolerance":1e-9},**kw)


def integer(x,scale=H):
    return [round(float(a)*scale) for a in x]


def split(x):
    # Positive weights normalized exactly at scale H.
    y=np.maximum(x,0)
    z=integer(y/sum(y))
    z[int(np.argmax(y))]+=H-sum(z)
    require(min(z)>=0 and sum(z)==H,"mixture")
    return z


def mass(v):
    return [sum(x for x,h in zip(v,groups) if h==g) for g in range(7)]


def raw(v,rows):
    return [round_ratio(sum(a*b for a,b in zip(r,v))*U,S*H) for r in rows]


def round_ratio(a,b):
    return (2*a+b)//(2*b)


def legal(v,row,y):
    # Strict L1 coordinate test inside the minimum allowed disk.
    err=abs(sum(a*b for a,b in zip(row,v))-y*(S//U)*H)+H
    return 2*E*err<=S*H


def witness(x,y,rows,idx):
    a,b=raw(x,rows),raw(y,rows)
    gap=max(abs(u-v) for u,v in zip(mass(x),mass(y)))
    mean=[(u+v)//2 for u,v in zip(a,b)]
    if (gap*4096 >= H and all(legal(v,rows[i],mean[i]) for v in (x,y) for i in idx)):
        return dict(x=x,y=y,gap=gap,common=[mean[i] for i in idx])
    return None


def dual_lp(A,err,c,ia,ib):
    # Minimize weighted l1 norm of a separating affine functional.
    nr,nc=A.shape
    both=sorted(set(ia)&set(ib))
    plus=sorted(set(ia)-set(ib))
    minus=sorted(set(ib)-set(ia))
    M=np.column_stack([np.ones(nc),A.T,-A.T])
    signs=plus+minus
    z=np.array([-1.]*len(plus)+[1.]*len(minus))
    result=lp(np.r_[0.,err,err],A_ub=z[:,None]*M[signs] if signs else None,
              b_ub=z*c[signs] if signs else None,
              A_eq=M[both] if both else None,b_eq=c[both] if both else None,
              bounds=[(None,None)]+[(0,None)]*(2*nr))
    if result.success:
        return result.x[1:nr+1]-result.x[nr+1:]
    return None


def primal(A,ia,ib,c,cols,rows,idx):
    b=np.vstack([np.ones(A.shape[1]),A])
    B=np.column_stack([b[:,ia],-b[:,ib]])
    m=len(ia)
    res=lp(np.r_[-c[ia],c[ib]],A_eq=np.vstack([B,np.r_[np.ones(m),np.zeros(len(ib))]]),
           b_eq=np.r_[np.zeros(len(b)),1.])
    if not res.success or -res.fun<1/4096:
        return None
    v,w=np.zeros(89),np.zeros(89)
    v[[cols[i] for i in ia]]=res.x[:m]
    w[[cols[i] for i in ib]]=res.x[m:]
    return witness(split(v),split(w),rows,idx)


def radius(q,mat,errs,c,ia,ib):
    # Exact scaled bound, normalization cancels a common offset.
    residual=c-mat@q
    return max(residual[ia])-min(residual[ib])+sum(abs(q)*errs)*2


def test(last,rows,err):
    idx=indices(last)
    mat=np.array([rows[i] for i in idx],dtype=object).T
    b=np.array([err[i] for i in idx],dtype=object)
    A=np.asarray(mat.T,float)/S
    scale=np.asarray(b,float)/max(b)
    lab=np.eye(7)[list(groups)]
    stats=dict(dual=0,primal=0,targets=0)
    unresolved=[]
    maximum=0
    traps=[]
    # A diameter below 1/4096 gives midpoint error below 1/8192.
    cutoff=H*S//4096
    for u,v in combinations_with_replacement(range(35),2):
        cols=sorted(set(supports[u])|set(supports[v]))
        ia,ib=([cols.index(i) for i in supports[t]] for t in (u,v))
        a=A[:,cols]
        g=lab[cols]
        init=np.linalg.pinv(np.vstack([np.ones(len(cols)),a]).T)@g
        local=mat[cols]
        failed=False
        worst=0
        for k in sorted(set(triples[u]+triples[v])):
            c=g[:,k]
            target=np.array([int(t)*H*S for t in c],dtype=object)
            q=np.array(integer(init[1:,k]),dtype=object)
            for s in (1,-1):
                stats["targets"]+=1
                r=radius(s*q,local,b,s*target,ia,ib)
                if r>=cutoff:
                    stats["dual"]+=1
                    z=dual_lp(a,scale,s*c,ia,ib)
                    if z is not None:
                        r=min(r,radius(np.array(integer(z),dtype=object),local,b,s*target,ia,ib))
                if r>=cutoff:
                    stats["primal"]+=1
                    win=primal(a,ia,ib,s*c,cols,rows,idx)
                    if win:
                        traps.append(dict(pair=[u,v],**win))
                    unresolved.append([u,v])
                    failed=True
                    break
                worst=max(worst,r)
            if failed:
                break
        if not failed:
            maximum=max(maximum,worst)
    print(last,stats,"unresolved",len(unresolved),"traps",len(traps),
          "resolved midpoint ppm",maximum/(2*H*S)*1e6,flush=True)
    return dict(stats=stats,unresolved=unresolved,traps=traps,worst=maximum)


if __name__=="__main__":
    rows,e=operator()
    emit("geometry",dict(waves=pin("waves"),endings=[test(i,rows,e) for i in (27,28,29)]))

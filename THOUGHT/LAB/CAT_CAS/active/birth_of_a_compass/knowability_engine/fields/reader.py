"""Certified support envelopes with a callback for actual adaptive acquisition.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from records import S,U,supports,triples,groups,indices,require,operator,emit,pin,load
from geometry import lp,integer
from itertools import combinations_with_replacement
import numpy as np
from functools import lru_cache
from collections import Counter

T=1<<43
D=S*T
SCALE=4096
labels=np.eye(7)[list(groups)]
A0,e0=operator()
A=np.array(A0,dtype=object)
noise=np.array(e0,dtype=object)
work=Counter()


def up(z):
    return -((-int(z))//(D//U))


def solve(c,M,rhs,ones):
    nrow=len(M)
    work["lp"]+=1
    result=lp(-c,A_ub=np.vstack([M,-M])*SCALE,b_ub=rhs*SCALE,
              A_eq=ones,b_eq=np.ones(len(ones)))
    if not result.success:
        return None
    u=result.ineqlin.marginals*SCALE
    return u[nrow:]-u[:nrow]


def dual(v):
    return np.array(integer(v,T),dtype=object)


@lru_cache(None)
def model(k,last):
    cols=list(supports[k])
    mat=A[indices(last)][:,cols]
    m=np.asarray(mat,float)/S
    P=np.linalg.pinv(np.vstack([np.ones(len(cols)),m]))
    return mat,m,labels[cols],P


def envelope(k,last,Y):
    mat,m,g,P=model(k,last)
    eps=noise[indices(last)]
    y=np.asarray(Y,float)/S
    f=np.asarray(eps,float)/S
    x=P@np.r_[1.,y]
    resid=m@x-y
    work["tested"]+=1

    def excludes(q):
        # All vertices of the proposed simplex lie beyond this reply box.
        u=q@mat
        return min(u)>q@Y+abs(q)@eps or max(u)<q@Y-abs(q)@eps

    if max(abs(resid))>max(f) and excludes(dual(resid/max(abs(resid)))):
        work["linear_reject"]+=1
        return None
    if min(x)<0 and excludes(dual(P[x.argmin(),1:])):
        work["vertex_reject"]+=1
        return None
    n=len(x)
    rhs=np.r_[y+f,-y+f]
    if min(x)<0 or max(abs(resid))>max(f):
        work["lp"]+=1
        M=np.column_stack([np.vstack([m,-m]),-np.ones(2*len(Y))])
        best=lp(np.r_[np.zeros(n),1.],A_ub=M*SCALE,b_ub=rhs*SCALE,
                A_eq=np.array([np.r_[np.ones(n),0.]]),b_eq=[1.],
                bounds=[(0,None)]*n+[(None,None)])
        if best.success:
            v=best.ineqlin.marginals
            if excludes(dual(v[:len(y)]-v[len(y):])):
                work["lp_reject"]+=1
                return None
    lo,hi=[0]*7,[0]*7
    for i in triples[k]:
        h=g[:,i]
        def bound(sign):
            c=sign*h
            tag=np.array([int(a)*D for a in c],dtype=object)
            def price(q):
                return up(q@Y+abs(q)@eps+max(tag-q@mat))
            b=min((1 if sign==1 else 0)*U,price(dual(c@P[:,1:])))
            if b-sign*(h@x)*U>U//16384:
                r=solve(c,m,rhs,np.ones((1,n)))
                if r is not None:
                    b=min(b,price(dual(r)))
            return b
        lo[i],hi[i]=-bound(-1),bound(1)
        if lo[i]>hi[i]:
            work["interval_reject"]+=1
            return None
    return lo,hi


def posterior(Y,last,allowed):
    parts={}
    for k in allowed:
        p=envelope(k,last,Y)
        if p is not None:
            parts[k]=p
    require(bool(parts),"no compatible worlds")
    l,h=zip(*parts.values())
    lo,hi=[min(v) for v in zip(*l)],[max(v) for v in zip(*h)]
    width=max(b-a for a,b in zip(lo,hi))
    return dict(lo=lo,hi=hi,survivors=list(parts),width=width),parts


def conditioned(Y,j,k,l,parts):
    # Two worlds matching this prefix and some common unseen last reply.
    a,m,g,_=model(k,j)
    b,n,h,_=model(l,j)
    r,s=len(g),len(h)
    eps=noise[indices(j)]
    e=np.r_[eps[:-2],eps[:-2],2*eps[-2:]]
    data=np.r_[Y,Y,0,0]
    ub=np.asarray(np.r_[data+e,-data+e],float)/S
    mat=np.zeros((106,r+s),dtype=object)
    mat[:52,:r]=a[:52]
    mat[52:104,r:]=b[:52]
    mat[-2:,:r]=a[-2:]
    mat[-2:,r:]=-b[-2:]
    M=np.asarray(mat,float)/S
    eq=np.zeros((2,r+s))
    eq[0,:r]=1
    eq[1,r:]=1
    worst=0
    for i in sorted(set(triples[k]+triples[l])):
        for sign in (1,-1):
            x,z=(k,l) if sign==1 else (l,k)
            gap=parts[x][1][i]-parts[z][0][i]
            if gap<=worst:
                continue
            c=sign*np.r_[g[:,i],-h[:,i]]
            v=solve(c,M,ub,eq)
            if v is not None:
                q=dual(v)
                rem=np.array([int(t)*D for t in c],dtype=object)-q@mat
                gap=min(gap,up(q@data+abs(q)@e+max(rem[:r])+max(rem[r:])))
            worst=max(worst,gap)
    return worst


def choose(Y,parts):
    if len(parts)>4:
        counts=[sum(a in parts and b in parts for a,b in d["unresolved"])
                for d in load("geometry")["endings"]]
        return "unresolved_pairs",counts
    scores=[max(conditioned(Y,j,a,b,parts) for a,b in combinations_with_replacement(parts,2))
            for j in (27,28,29)]
    return "diameter",scores


def compass(ask):
    Y=np.array([z*(S//U) for j in range(1,27) for z in ask(j)],dtype=object)
    before,parts=posterior(Y,0,range(35))
    kind,scores=choose(Y,parts)
    last=min(range(3),key=lambda k:scores[k])+27
    chosen=ask(last)
    data=np.r_[Y,np.array(chosen,dtype=object)*(S//U)]
    after=posterior(data,last,parts)[0]
    return dict(before=before,choice=last,metric=kind,scores=scores,after=after)


def run(packet):
    asked=[]
    def ask(j):
        require(j not in asked and len(asked)<27,"budget")
        asked.append(j)
        return packet[2*j-2:2*j]
    result=compass(ask)
    require(asked==list(range(1,27))+[result["choice"]],"path")
    # Only now evaluate the unused fixed counterfactuals.
    fixed=[]
    for j in (27,28,29):
        if j==result["choice"]:
            fixed.append(result["after"])
        else:
            Y=np.array([packet[i]*(S//U) for i in indices(j)],dtype=object)
            fixed.append(posterior(Y,j,result["before"]["survivors"])[0])
    return dict(**result,fixed=fixed)


if __name__=="__main__":
    observed=load("observed")
    result=[]
    for i,packet in enumerate(observed["samples"],1):
        result.append(run(packet))
        if i%30==0:
            print(i,work,flush=True)
    emit("answers",dict(observed=pin("observed"),work=dict(work),packets=result))
    print(work)

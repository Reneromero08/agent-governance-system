"""After the blind score, check the separation and pure mode criteria.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model
"""
from base import *
from flint import nmod_mat
from itertools import combinations_with_replacement as pairs


def witnesses(d,h):
    seeds={12451:(5,5,7,1,7,132,2),4027:(3,13,69,1,17,125,1)}
    if d not in seeds:
        return []
    e,p,a,b,q,u,v=seeds[d]
    need(e*e==h and 4*q*p**(e//2)<d,"independence")
    for t,x,y in [(p,a,b),(q,u,v)]:
        need(prime(t) and x*x+d*y*y==4*t**e and y%t!=0 and (x-y)%2==0,"principal")
    return list(seeds[d])


def cover(block,T):
    # Annihilator masks predict the two thresholds without counting joint tuples.
    masks=[sum(1<<i for i,(p,g) in enumerate(block) if row[g]) for row in T[1:]]
    def first(x):
        need(x,"unseparated")
        return (x&-x).bit_length()
    reach=max(first(x) for x in masks)
    full=max(first(x&y) for x,y in pairs(masks,2))
    keys=[() for _ in T]
    prefix=[]
    for k,(p,g) in enumerate(block,1):
        keys=[a+(r[g],) for a,r in zip(keys,T,strict=True)]
        width=len(set(keys))
        need((width==len(T))==(k>=full),"separation")
        prefix.append([p,width])
    gap=None
    if reach<full:
        cut=(1<<(full-1))-1
        i,j=next((i,j) for i,x in enumerate(masks,1) for j,y in enumerate(masks,1)
                 if not (x&y&cut))
        f=lambda t: tuple(t[g] for p,g in block[:full-1])
        seen={}
        for k,t in enumerate(T):
            key=f(t)
            if key in seen:
                gap=dict(kernels=[i,j],alias=[seen[key],k],common=list(key))
                break
            seen[key]=k
        need(gap is not None,"collision")
    return dict(reach=block[reach-1][0],separate=block[full-1][0],gap=gap,profile=prefix)


def shells(F,M):
    # Count half of the vectors using (2ax+by)^2 + D y^2 = 4an.
    out={}
    for i,(a,b,c) in enumerate(F):
        d=4*a*c-b*b
        for y in range(isqrt(4*a*M//d)+1):
            k=isqrt(4*a*M-d*y*y)
            lo=-((k+b*y)//(2*a)) if y else 1
            for x in range(lo,(k-b*y)//(2*a)+1):
                n=a*x*x+b*x*y+c*y*y
                need(0<n<=M,"box")
                col=out.setdefault(n,{})
                col[i]=col.get(i,0)+1
    return out


def certificate(H,size,p):
    # Each selected n contributes one coprime multiplicativity equality at p*n.
    field=1009
    echelon={}
    pivots=[]
    for n in sorted(H):
        if not n%p:
            continue
        w=H[n].copy()
        while w:
            i=min(w)
            if i not in echelon:
                echelon[i]={k:v*pow(w[i],-1,field)%field for k,v in w.items()}
                pivots.append(n)
                break
            t=w[i]
            for k,u in echelon[i].items():
                w[k]=(w.get(k,0)-t*u)%field
                if not w[k]:
                    del w[k]
        if len(pivots)==size:
            break
    need(len(pivots)==size and pivots[0]==1,"rank")
    B=nmod_mat([[H[n].get(i,0) for i in range(size)] for n in pivots],field)
    det=int(B.det())
    need(det,"independent determinant")
    return dict(p=p,pivots=pivots,det=det,max_product=p*pivots[-1],
                inside=sum(p*n<=N for n in pivots))


def analyze(field,law,r):
    d,F,_=field
    h,T=law["total"],law["phase"]
    split=[(p,g) for p,g,k in zip(P,r["rootlinks"],r["degree"]) if k==2]
    left=cover([(p,g) for p,g in split if p<=97],T)
    right=cover([(p,g) for p,g in split if 97<p<=131],T)
    need(left["reach"]==next(p for p,n,t in r["steps"] if n==len(F)),"generation")
    need(left["profile"]==[[p,t] for p,n,t in r["steps"]],"prefix")
    ps=[p for p,g in split if p<=left["separate"]]
    H=shells(F,d//min(ps))
    proof=[certificate(H,len(F),p) for p in ps]
    # Removing an entire row leaves distinct choices in the abstract model.
    options=sorted(set(g for p,g in split if p<=97))
    need(len(options)>=2,"no alternative")
    return dict(d=d,n=len(F),left=left,right=right,principals=witnesses(d,h),
                multiplicativity=proof,two_legal_centers=options[:2])


if __name__=="__main__":
    rows=[]
    for item in zip(load("secret"),load("basis"),load("extension"),strict=True):
        result=analyze(*item)
        print(result["d"],result["left"]["gap"],result["right"]["separate"],
              [q["max_product"] for q in result["multiplicativity"]],flush=True)
        rows.append(result)
    save("rigidity",rows)

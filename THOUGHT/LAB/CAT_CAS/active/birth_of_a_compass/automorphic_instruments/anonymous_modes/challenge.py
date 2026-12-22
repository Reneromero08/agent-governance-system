"""Construct right inverses using exact character values, then check by multiplication.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access
"""
from math import prod
from itertools import combinations
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../prime_return").resolve()))
from base import *
data=load("sealed")
P=data["primes"]
Q=data["aux"]
roots={int(k):g for k,g in data["roots"].items()}
need(P==[p for p in range(2,200) if prime(p)] and len(Q)==64 and
     len(set(Q))==64 and min(Q)>401,"panel")
for q,g in roots.items():
    need(prime(q) and all(pow(g,(q-1)//f,q)!=1 for f in range(2,q)
                          if (q-1)%f==0 and prime(f)),"primitive")
for q in Q:
    need((q-1)%675==0,"auxiliary order")


@lru_cache(None)
def phases(q,m):
    # Traverse actual residues, independently of the generator's projection.
    x=1
    phases={}
    for j in range(q-1):
        if x<=199:
            phases[x]=j%m
        x=x*roots[q]%q
    need(x==1 and len(phases)==199,"character")
    return phases


def interpolation(m):
    n=len(P)
    # Each row starts with one local character followed by its coordinates.
    rows=[[phases(q,m)[p] for p in P]+[int(i==j) for j in range(len(Q))]
          for i,q in enumerate(Q)]
    for j in range(n):
        i=next(i for i in range(j,len(Q)) if gcd(rows[i][j],m)==1)
        rows[j],rows[i]=rows[i],rows[j]
        c=pow(rows[j][j],-1,m)
        rows[j]=[c*x%m for x in rows[j]]
        for i in range(len(Q)):
            if i!=j:
                a=rows[i][j]
                rows[i]=[(x-a*y)%m for x,y in zip(rows[i],rows[j])]
    W=[x[n:] for x in rows[:n]]
    for i,w in enumerate(W):
        for j,p in enumerate(P):
            need(sum(phases(q,m)[p]*k for q,k in zip(Q,w))%m==int(i==j),"delta")
    return W


def span(rows,mod):
    origin=rows[0]
    pts={tuple(0 for m in mod)}
    for x in rows[1:]:
        pts={tuple((a+t*(b-o))%m for a,b,o,m in zip(v,x,origin,mod))
             for v in pts for t in range(max(mod))}
    return len(pts)


def rivals(b,t):
    spec=b["spec"]
    mod=[m for q,m in spec]
    states=b["states"]
    n=len(states)
    g=t["first"]
    need(n==prod(mod) and len(g)==len(mod)+1,"rank")
    for i,j in product(range(n),repeat=2):
        target=[(x+y-z)%m for x,y,z,m in zip(states[i],states[j],states[0],mod)]
        need(states[t["table"][i][j]]==target,"wrong addition")
    need(span([states[j] for j in g],mod)==n,"generators")
    # For each prefix, choose a twist trivial there, detected by the next request.
    order=max(mod)
    masks=[]
    for k in range(len(g)):
        def mask(h):
            return [sum((a-o)*v*(order//m) for a,o,v,m in zip(x,states[0],h,mod))%order
                    for x in states]
        v=next(y for y in ([1]*n,) if y[g[0]]) if not k else next(
            y for y in map(mask,states) if not any(y[i] for i in g[:k]) and y[g[k]])
        masks.append(v)
    # Losing the affine restriction gives one independently variable row.
    return dict(directions=n,masks=masks,fixed_modulus=str(prod([263]+Q+[q for q,m in spec])),
                file_span=span(states[:len(g)],mod))


def product_tau():
    # Multiply each (1-q^j) factor 24 times with integer coefficients.
    a=[1]+[0]*198
    for j in range(1,199):
        for _ in range(24):
            for k in range(198,j-1,-1):
                a[k]-=a[k-j]
    return [0]+a


def test(b,t):
    a=rivals(b,t)
    n=a["directions"]
    need((a["file_span"]==n)==t["plain"],"file span")
    spec=b["spec"]
    m=max(h for q,h in spec)
    worst=R(10)
    counts=0
    for p,row in zip(P,b["data"],strict=True):
        sign=(-1)**sum(phases(q,2)[p] for q in Q+[q for q,h in spec])
        z=C(0,2*R.pi()*phases(263,262)[p]/262).exp()*sign*T[p]/(p**5*R(p).sqrt())
        need(T[p]!=0,"zero tau")
        grid=[(z*C(0,2*R.pi()*j/m).exp()).real for j in range(m)]
        dist=min(abs(x-y).lower() for x,y in combinations(grid,2))
        need(dist>R("1e-8"),"aliased axis")
        worst=min(worst,dist)
        for i,x in enumerate(b["states"]):
            h=sum(v*phases(q,r)[p]*(m//r) for v,(q,r) in zip(x,spec))%m
            need(abs(grid[h]*10**14-row[i])<R(1)/2,"independent coefficient")
            if p in b["target"]:
                for k,v in enumerate(a["masks"]):
                    j=t["first"][k]
                    if i==j:
                        need(abs(grid[h]-grid[(h+v[i])%m])>R("1e-8"),"rival")
                        counts+=1
    a.update(prefix_witnesses=counts,min_separation=float(worst))
    return a


T=product_tau()
W={str(m):interpolation(m) for m in [25,27]}
reports=[test(b,t) if "spec" in b else None
         for b,t in zip(data["banks"],load("laws"),strict=True)]
save("rivals",dict(inverses=W,banks=reports))
print("prefix rivals",sum(b["prefix_witnesses"] for b in reports if b))

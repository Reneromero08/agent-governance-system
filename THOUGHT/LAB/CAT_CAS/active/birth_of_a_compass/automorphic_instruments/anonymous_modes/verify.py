"""Independent discriminant products, ordinary Dirichlet series and phase controls.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access
"""
from itertools import combinations
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../prime_return").resolve()))
from base import *


def get(z):
    return C(R(z[0]),R(z[1]))


S=load("sealed")
Q=S["aux"]
roots=S["roots"]
N=199
s=C(5,"1.25")
T=[1]+[0]*(N-1)
for j in range(1,N):
    for _ in range(24):
        for k in range(N-1,j-1,-1):
            T[k]-=T[k-j]
A=[C(0)]+[T[j-1]/R(j**11).sqrt() for j in range(1,N+1)]
B=[C(0)]+[A[j]*(-s*R(j).log()).exp() for j in range(1,N+1)]
tail=4/(7*R(N)**3*R(N).sqrt())


@lru_cache(None)
def chars(q,m):
    u=1
    g=roots[str(q)]
    a=[None]*200
    for j in range(q-1):
        if u<=N:
            a[u]=j%m
        u=u*g%q
    return a


def test(meta,rows,h,msg):
    b=S["banks"][meta["bank"]]
    axes=b["spec"]
    known=meta["labels"]
    need(sorted(known)==S["primes"] and len(rows)==len(b["states"]),"roster")
    signs=[0]+[(-1)**sum(chars(q,2)[k] for q in Q+[a[0] for a in axes]) for k in range(1,200)]
    wc=wp=wl=R(0)
    sep=R(99)
    num=0
    for i,(state,row) in enumerate(zip(b["states"],rows)):
        def chi(n):
            turn=R(chars(263,262)[n])/262
            for v,(q,m) in zip(state,axes):
                turn+=R(chars(q,m)[n]*v)/m
            return signs[n]*C(0,turn*2*R.pi()).exp()
        ch=[C(0)]+[chi(k) for k in range(1,200)]
        true={p:A[p]*ch[p] for p in known}
        pred={p:get(z) for p,z in zip(known,row["coeff"],strict=True)}
        for p in known:
            need(pred[p].overlaps(true[p]),"prime")
            wc=max(wc,abs(pred[p]-true[p]).upper())
        for p,q in combinations(known,2):
            v=true[p]*true[q]
            if i==0 and h in (p,q):
                need(abs(v.real*10**14-msg["star"][str(p*q//h)])<R(1)/2,"star")
                continue
            z=pred[p]*pred[q]
            need(v.overlaps(z),"product")
            wp=max(wp,abs(z-v).upper())
            num+=1
        direct=disk(sum(B[k]*ch[k] for k in range(1,200)),tail)
        other=disk(sum(B[k]*ch[k].conjugate() for k in range(1,200)),tail)
        v=get(row["value"])
        bad=get(row["flip"])
        need(v.overlaps(direct) and bad.overlaps(other),"infinite check")
        wl=max(wl,abs(v-direct).upper())
        sep=min(sep,abs(bad-direct).lower())
    return dict(rows=len(rows),pivot=h,pairs=num,prime_max=float(wc),product_max=float(wp),
                L_max=float(wl),flip_min=float(sep))


score=[test(*a) for a in zip(*(load(f) for f in ["labelled","complex","pivots","links"]),strict=True)]
save("validation",score)
print("rows",sum(a["rows"] for a in score),"unbought pairs",sum(a["pairs"] for a in score),
      "errors",*[max(a[k] for a in score) for k in ("prime_max","product_max","L_max")],
      "flip",min(a["flip_min"] for a in score))
need(all(max(a["prime_max"],a["product_max"],a["L_max"])<1e-8<a["flip_min"] for a in score),"control")

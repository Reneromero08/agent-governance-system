"""Exact Fourier rank lower bounds from eta products and reflected projections.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error fricke.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compute the joint kernel on full cusp spaces
OFF-FRAME: even weight twelve, trivial character, Fricke sign fixed and known level
"""
import sys
from pathlib import Path
from itertools import combinations
from functools import cache
from math import prod
from flint import acb,arb,ctx
base=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(base/"two_masks"))
from observe import read,save,guard,need
ctx.prec=416

from flint import fmpz_mat
from math import gcd,isqrt


def candidates(N):
    div=[d for d in range(1,N+1) if N%d==0]
    for size in range(1,min(5,len(div))+1):
        for b in combinations(div,size):
            for cuts in combinations(range(1,24),size-1):
                r=tuple(y-x for x,y in zip((0,)+cuts,cuts+(24,)))
                if sum(x*y for x,y in zip(b,r))%24 or sum(N//x*y for x,y in zip(b,r))%24:
                    continue
                t=prod(x**y for x,y in zip(b,r))
                if isqrt(t)**2==t:
                    yield list(zip(b,r)),isqrt(t)


def fourier(exps,B):
    h=sum(x*y for x,y in exps)//24
    a=[0]*(B+1)
    a[h]=1
    e=[0]*(B+1)
    for d,r in exps:
        for j in range(d,B+1,d):
            for i in range(j,B+1,j):
                e[i]-=j*r
    for n in range(h+1,B+1):
        s=sum(a[i]*e[n-i] for i in range(h,n))
        need(s%(n-h)==0,"integrality")
        a[n]=s//(n-h)
    return a[1:]


def spaces(N):
    # 6 | N eliminates both elliptic terms. At weight 12 dim = 11 index/12 - cusps/2.
    B=2*N
    cusps=sum(sum(gcd(j,t)==1 for j in range(1,t+1))
              for d in range(1,N+1) if N%d==0 for t in [gcd(d,N//d)])
    dim=(11*B-6*cusps)//12
    basis={1:[],-1:[]}
    witness={1:[],-1:[]}
    for exps,root in candidates(N):
        a=fourier(exps,B)
        b=fourier([(N//d,r) for d,r in exps],B)
        for sign,rows in basis.items():
            row=[root*x+sign*N**6*y for x,y in zip(a,b)]
            if fmpz_mat(rows+[row]).rank()>len(rows):
                rows.append(row)
                witness[sign].append([list(z) for z in exps])
        if sum(map(len,basis.values()))==dim:
            break
    def data(rows):
        seen=[[x for j,x in enumerate(row,1) if j%6] for row in rows]
        return [len(rows),fmpz_mat(seen).rank()]
    both=basis[1]+basis[-1]
    need(len(both)==dim,"incomplete")
    need(data(basis[-1])[1]==len(basis[-1]),"minus rank")
    need(data(basis[1])[1]==len(basis[1])-int(N==36),"plus rank")
    # Independent lower witness in the joint kernel at N=36.
    if N==36:
        w=fourier([(6,24)],B)
        need(w[5]==1 and all(x==0 for j,x in enumerate(w,1) if j%6),"Delta(6z)")
        need(fmpz_mat(basis[1]+[w]).rank()==len(basis[1]),"Delta membership")
        ext=[[x for j,x in enumerate(z,1) if j%6 or j==6] for z in basis[1]]
        need(fmpz_mat(ext).rank()==len(basis[1]),"one extra reading")
    # Check the unsigned finite loss equals an entire lower space of dilations.
    need(len(both)-data(both)[1]=={6:1,12:2,18:3,36:9}[N],"unsigned")
    return dict(N=N,dimension=dim,span=len(both),plus=data(basis[1]),minus=data(basis[-1]),
                combined=data(both),limit=B,plus_products=witness[1],minus_products=witness[-1])


if __name__=="__main__":
    results=[spaces(N) for N in [6,12,18,36]]
    for r in results:
        print({k:v for k,v in r.items() if not k.endswith("products")})
    save("spaces",results,"--check" in sys.argv)

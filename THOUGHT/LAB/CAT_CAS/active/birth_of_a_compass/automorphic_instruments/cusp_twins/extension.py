"""Exact counterexamples in a larger local class, with common degree and integral coefficients.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate a changed reflection scale from genuine local loss and predict an intact critical value
OFF-FRAME: normalized real modular waves, integer dual expansions, good prime erasures and a separate balanced product model
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,need,load,save
from flint import arb as R,acb as C,ctx
from math import isqrt,gcd,prod
ctx.prec=245
ctx.threads=1


def mul(a,b,h):
    return [sum(a[j]*b[n-j] for j in range(n+1)) for n in range(h+1)]


def apply(a,m,c,t,count,h):
    # Multiply a series by (1+c X^m+t^m X^(2m))^count, truncating only after degree h.
    need(c*c<=4*t**m and count>=1,"root bound")
    v=[1]+[0]*h
    if m<=h:
        v[m]=c
    if 2*m<=h:
        v[2*m]=t**m
    while count:
        if count%2:
            a=mul(a,v,h)
        count//=2
        v=mul(v,v,h)
    return a


def build(series,t):
    work=series[:]
    factors=[]
    h=len(series)-1
    for j in range(1,h+1):
        v=-work[j]
        cap=isqrt(4*t**j)
        q,r=divmod(abs(v),cap)
        for c,n in ((cap,q),(r,int(r>0))):
            if n:
                c=c if v>0 else -c
                factors.append([j,c,n])
                work=apply(work,j,c,t,n,h)
    need(work==[1]+[0]*h,"formal inversion")
    return factors


def panel(k,b):
    rows=[]
    for p in range(2,len(b)+1):
        if any(p%j==0 for j in range(2,isqrt(p)+1)):
            continue
        y=[1]
        n=p
        while n<=len(b):
            y.append(b[n-1])
            n*=p
        rows.append(dict(p=p,h=len(y)-1,f=build(y,p**(k-1))))
    return dict(k=k,local=rows)


def degree(r):
    return sum(2*j*n for j,c,n in r["f"])


def check(data,b,D):
    # Independent expansion by division of 1 by the assembled denominator.
    actual=[1]*len(b)
    for r in data["local"]:
        p,h=r["p"],r["h"]
        padding=(D-degree(r))//2
        need(padding>h,"padding")
        r["f"].append([padding,0,1])
        need(degree(r)==D,"degree")
        a=[1]+[0]*h
        for j,c,count in r["f"]:
            a=apply(a,j,c,p**(data["k"]-1),count,h)
        y=[1]
        for j in range(1,h+1):
            y.append(-sum(a[i]*y[j-i] for i in range(1,j+1)))
        for n in range(p,len(b)+1,p):
            m=n
            i=0
            while m%p==0:
                m//=p
                i+=1
            actual[n-1]*=y[i]
    need(actual==b,"reassembly")


if __name__=="__main__":
    short=apply(apply([1,2,2,-8],1,-2,2,1,3),3,4,2,2,3)
    need(short==[1,0,0,0],"degree 14")
    targets=[r["dual"] for r in load("coefficients")]
    panels=[panel(x["weight"],b) for x,b in zip(load("centers"),targets,strict=True)]
    D=max(degree(r)+2*(r["h"]+1) for a in panels for r in a["local"])
    for a,b in zip(panels,targets,strict=True):
        check(a,b,D)
    print("uniform degree",D,"records",len(panels),"prefix length",len(targets[0]))
    save("extensions",dict(D=D,panels=panels))

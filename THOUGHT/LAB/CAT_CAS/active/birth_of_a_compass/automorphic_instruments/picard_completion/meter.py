"""Independent product and height-domain sensors. No completion formula in either.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the completion shift from independent gas and unfolded spatial measurements
OFF-FRAME: full Gaussian inputs, fixed pure harmonic, certified cusp windows
"""
from field import *
from euler import prime
from math import factorial
from functools import lru_cache

def integral_bound(k,b):
    # Integral of w^(k-1) exp(-b w) sqrt(pi/(2 b w)).
    return (pi*factorial(k-1)*factorial(k-2)/2).sqrt()/b**k

def allowance(h,s,t):
    need(15<=s<=23 and abs(t)<=11 and 4<=h<=16,"region")
    k=h+s
    a=(arb(k)/66).atan()
    b=2*pi*a.sin()
    tail=arb(2).sqrt()*arb(10)**(5-s)*2/(s-5)*(66*a).exp()*integral_bound(k,b)
    strip=arb(3)/5
    b=2*pi*strip.cos()
    norm=2*10**46*(abs(t)*strip).exp()*integral_bound(k,b)
    alias=2*norm/((2*pi*strip*N).exp()-1)
    # Low mesh nodes, left of -3.
    a=arb(1)/50
    b=2*pi*a.sin()
    count=arb(2).sqrt()*100*10**(h+3)
    lo=count*(pi/(2*b)).sqrt()*(66*a-3*(k-arb(1)/2)).exp()/(k-arb(1)/2)
    # High mesh nodes, right of 4.5.
    need((arb(9)/2).exp()>90 and k<=39,"high mesh")
    hi=count*10**46*90**(k-1)*arb(-450).exp()/4
    return (tail+alias+lo+hi).upper()

def spatial(grid,h,s,t):
    z=sum(unrect(v)*(acb(s-1,t)*j/N).exp() for j,v in enumerate(grid["nodes"],-3*N))/N
    e=arb(0,allowance(h,s,t))
    return z+acb(e,e)

@lru_cache(None)
def factors(i):
    u,v,_=source.files[i]
    W,C=source.table(u),source.table(v)
    d=(C[2,1]**2-C[5,0]).sqrt()
    out=[]
    for a in range(1,23):
        for b in range(a+1):
            q=a*a+b*b
            if q>484 or not (prime(q) or (b==0 and prime(a) and a%4==3)):
                continue
            for eps in ([1,-1] if 0<b<a else [1]):
                c=C[a,b]
                w=d*W.get((a,b),arb(0))*eps
                out.append((c,w,arb(q).log()/2,eps*(arb(b)/a).atan()))
    need(len(out)==93,"primes")
    return out

def product(i,h,sign,s,t):
    y=acb(1)
    for c,w,l,theta in factors(i):
        z=(-acb(s,t)*l-acb(0,h*theta)).exp()
        y/=1-(c+sign*w)*z+z*z
    # Each prime costs <= 4 q^(-d), at most q representatives.
    d=arb(s-1)/2
    miss=4*arb(484)**(2-d)/(d-2)
    err=arb(0,(abs(y)*(miss.exp()-1)).upper())
    return y+acb(err,err)

def measure(i,args,reflection=False,controls=False):
    key=get("setting")
    h,sign=key["h"],key["sign"][i]
    g=get("grid"+str(i))
    out=[]
    for s,t in args:
        v=dict(s=s,t=t,J=rect(spatial(g,h,s,t)),L=rect(product(i,h,sign,s,t)))
        if controls:
            v["reverse"]=rect(product(i,h,-sign,s,t))
        out.append(v)
    return dict(data=out,pair=g["pair"] if reflection else None)

bases=[(17,0),(19,-4)]
tests=[[(18,5)],[(15,7),(20,-11)]]
def shifts(cases):
    return [p for s,t in cases for p in ((s,t),(s+2,t))]
if __name__=="__main__":
    stage=sys.argv[1]
    if stage=="opening":
        v=measure(0,shifts([(17,t) for t in (-8,0,8)]),True)
    elif stage=="transfer":
        v=measure(1,shifts([bases[1]]))
    elif stage=="sealed":
        v=[measure(i,shifts(row)+[(bases[i][0]+1,bases[i][1])],i==1,True) for i,row in enumerate(tests)]
    else:
        raise ValueError(stage)
    record(stage,v)

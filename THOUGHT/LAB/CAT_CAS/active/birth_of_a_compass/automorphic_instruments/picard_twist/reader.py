"""Infer a norm by integer inequalities and request a distinguishing local sign.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct finite arithmetic from the location of spatial reflection and a selected Euler factor
OFF-FRAME: full Gaussian parent, prime quadratic twists trivial on units, height and prime access
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *

def prime(n):
    return n>=2 and all(n%p for p in range(2,isqrt(n)+1))

def size(z):
    return z[0]**2+z[1]**2

def above(n):
    a=isqrt(n)
    if a*a==n and a%4==3 and prime(a):
        return [[a,0]]
    if not prime(n):
        return []
    return [[x,isqrt(n-x*x)] for x in range(1,a+1) if isqrt(n-x*x)**2==n-x*x]

def addresses(limit):
    return [p for m in range(2,limit+1) for p in above(m)]

def character(l,z):
    # Map i to the chosen residue of the Gaussian generator at a split prime.
    # At an inert prime use the norm to the prime field.
    n=size(l)
    a,b=l
    x,y=z
    if b:
        p=n
        v=(x-y*a*pow(b,-1,p))%p
    else:
        p=a
        v=(x*x+y*y)%p
    s=pow(v,(p-1)//2,p)
    need(s in (0,1,p-1),"character")
    return -1 if s==p-1 else s

def candidates(packet):
    (x,X),(y,Y)=packet
    lo,hi=y-X,Y-x
    need(0<=lo<=hi,"moment orientation")
    first=1
    while first**320 < 1<<lo:
        first+=1
    out=[]
    while first**320 <= 1<<hi:
        if first%8==1:
            out+=above(first)
        first+=1
    return out

def separating(c,p):
    return bool(c) and all(size(l)!=size(p) for l in c) and len({character(l,p) for l in c})==len(c)

def query(packet):
    c=candidates(packet)
    p=None
    if len(c)>1:
        p=next((z for z in addresses(484) if separating(c,z)),None)
    return dict(options=c,ask=p)

def resolve(q,reply):
    c=q["options"]
    p=q["ask"]
    if p is not None:
        c=[l for l in c if character(l,p)==reply]
    if len(c)!=1:
        return dict(choice=None)
    return dict(choice=c[0],signs=[character(c[0],z) for z in addresses(484)])

if __name__=="__main__":
    if sys.argv[1]=="ask":
        protect(["opening"],"questions")
        r=[query(v) for v in get("opening")]
        record("questions",r)
        print("question counts",sorted(len(x["options"]) for x in r))
    elif sys.argv[1]=="decide":
        protect(["questions","reply"],"decisions")
        r=[resolve(q,v) for q,v in zip(get("questions"),get("reply"),strict=True)]
        record("decisions",r)
        print("unique",sum(x["choice"] is not None for x in r))
    else:
        raise ValueError("stage")

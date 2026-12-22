"""Second stage only. Ideal arithmetic independent of the measured lattice sums.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an erased Euler polynomial and global scale from critical line directions
OFF-FRAME: scalar real reflection, integer scale ceiling, one prime erasure, stable real polynomial grammar
"""
from common import *
def reduced(d):
    return [(a,b,(d+b*b)//(4*a)) for a in range(1,isqrt(d//3)+1)
            for b in range(-a,a+1) if (d+b*b)%(4*a)==0 and (d+b*b)//(4*a)>=a
            and (b>=0 or (abs(b)<a and (d+b*b)//(4*a)>a))]
def prime(n):
    return n>1 and all(n%i for i in range(2,isqrt(n)+1))
@lru_cache(None)
def size(d):
    h=len(reduced(d))
    need(prime(d) and d%8==7 and prime(h) and h>2,"cyclic prime order")
    need((d+1)//4>2,"2 nonprincipal")
    return h
def primitive(d,n):
    for y in range(isqrt(4*n//d)+1):
        a=4*n-d*y*y
        x=isqrt(a)
        if x*x==a and (x-y)%2==0 and gcd((x-y)//2,y)==1:
            return True
    return False
@lru_cache(None)
def index(d,p):
    if p==d:
        return -2
    if p==2:
        return 1
    if pow(-d,(p-1)//2,p)==p-1:
        return -1
    for k in range(size(d)//2+1):
        if primitive(d,p*2**k):
            return k
    raise ValueError("split prime class")
@lru_cache(None)
def local(d,l,p):
    if p==1:
        return arb(0),0
    k=index(d,p)
    if k==-1:
        return arb(0),-1
    if k==-2:
        return arb(1),0
    return 2*(2*pi*l*k/size(d)).cos(),1
def model(d,l,p):
    a,c=local(d,l,p)
    return -a/arb(p).sqrt(),arb(c)/p
def phase(d,l,p):
    f,z=roots(d,p,1,arb(1)/4)
    b,c=model(d,l,p)
    return f*project(1+b*z+c*z*z)
def locate(row):
    # Family promise only here. Do not overwrite the unrestricted fit.
    keep=set()
    for d,sign,p,bounds in row:
        if d not in (23,47,71) or sign!=1:
            continue
        for l in range(1,size(d)//2+1):
            for q in [1,p]:
                if all(lo<=x*10**21<=hi for x,(lo,hi) in zip(model(d,l,q),bounds)):
                    keep.add((d,l,q))
    need(len({(d,p) for d,l,p in keep})==1,"family fit")
    return sorted(keep)
def choose(row):
    src=locate(row)
    if len(src)==1:
        return None
    def separation(p):
        values=[phase(d,l,p) for d,l,_ in src]
        return min(int((abs(x-y)*10**15).lower().floor().unique_fmpz()) for x,y in combinations(values,2))
    best=max((separation(p),-p) for p in primes if p!=src[0][2])
    need(best[0]>100,"question")
    return -best[1]
def select(row,q,answer):
    options=locate(row)
    if q:
        options=[(d,l,p) for d,l,p in options if dec(answer).overlaps(phase(d,l,q))]
    need(len(options)==1,"decision")
    return list(options[0])
if __name__=="__main__":
    if sys.argv[1]=="ask":
        protect(["fits"],"requests")
        questions=list(map(choose,get("fits")))
        record("requests",questions)
        from collections import Counter
        print(Counter(questions))
    else:
        protect(["fits","requests","answers"],"choice")
        record("choice",[select(*x) for x in zip(get("fits"),get("requests"),get("answers"),strict=True)])

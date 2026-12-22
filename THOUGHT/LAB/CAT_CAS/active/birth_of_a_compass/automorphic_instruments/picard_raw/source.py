"""Discs for the full series from direct spatial shells and a separate Euler remainder.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rank certificate from unfiltered complex gas values with full infinite tails
OFF-FRAME: Gaussian unit symmetry, real weights, spectral enclosures and supplied Hecke laws
"""
from codec import *

from secrets import SystemRandom
import itertools
files=[("../picard_transport/odd","../picard_pair/even",2+1j),
       ("../picard_mixture/odd","../picard_mixture/second",2+1j),
       ("../picard_unpaired/odd","../picard_unpaired/cosine",4+1j)]
def table(file):
    data=get(file)
    return {(a,b):arb(l).union(arb(h))/data["scale"] for a,b,l,h in data["rows"]}

def energy(i):
    u,v,a=files[i]
    W,C=table(u),table(v)
    def parts(z):
        x,y=int(z.real),int(z.imag)
        h=max(abs(x),abs(y)),min(abs(x),abs(y))
        s=x*y*(abs(x)-abs(y))
        return C[h],W[h]*(1 if s>0 else -1) if s else arb(0)
    c,w=parts(a)
    need(w==1,"odd anchor")
    cc=parts(int((a*a.conjugate()).real))[0]
    v=(1+parts(a*a)[0]-cc)/2
    need(v>0 and v.overlaps(c*c-cc),"even anchor")
    d=v.sqrt()
    def val(z):
        c,w=parts(z)
        return c,d*w
    t=parts(a*(1+1j))[1]
    x=parts(1+1j)[0].intersection(t)
    return val,x

def reps(m):
    for x in range(1,isqrt(m)+1):
        y=isqrt(m-x*x)
        if x*x+y*y==m:
            yield complex(x,y)

def primes():
    for p in range(2,100001):
        if all(p%a for a in range(2,isqrt(p)+1)):
            yield p

def tail(val):
    # Positive majorant through 484 by norm, complete product at s=7.
    a=[arb(0) for _ in range(485)]
    a[1]=arb(1)
    full=arb(1)
    loss=arb(0)
    above=0
    for p in primes():
        q=p*p if p%4==3 else p
        count=2 if p%4==1 else 1
        if q>484:
            loss+=count*(1+arb(1)/q)/(q**3-1)
            continue
        pi=list(reps(q))
        need(len(pi)==count,"prime orbit")
        for z in pi:
            c,w=val(z)
            if abs(c+w)<2 and abs(c-w)<2:
                limits=[arb(q)**(-3)/arb(q).sqrt()]*2
            else:
                limits=[arb(1)/q**3,arb(1)/q**4]
                above+=1
            for factor in limits:
                full/=1-factor
                for m in range(q,485,q):
                    a[m]+=factor*a[m//q]
    # Two primes above each rational prime at most, each log <= 2/p^3.
    loss+=arb(2)/10**10
    rem=full*loss.exp()-sum(a)
    need(rem>0,"positive tail")
    return rem,dict(large=above,total=up(rem),small_prime_tail=up(full-sum(a)),missing_log=up(loss))

def draw():
    if "--check" in sys.argv:
        v=get("secret")
    else:
        rng=SystemRandom()
        v=dict(n=4*rng.randint(1,6),sign=[rng.choice([-1,1]) for _ in files],
               masses=[rng.randint(8,12) for _ in files],ids=list(range(1,10)))
        rng.shuffle(v["ids"])
    need(sorted(v["ids"])==list(range(1,10)) and v["n"] in range(4,25,4)
         and all(t in [-1,1] for t in v["sign"]) and all(8<=m<=12 for m in v["masses"]),"key")
    record("secret",v)
    return v
def weights(key,h):
    mask={8:1,9:7}.get(h,h)
    return [(i,key["masses"][i],key["sign"][i],h in (8,9) and i==0)
            for i in range(3) if mask>>i&1]

def signal(val,t,n):
    even,odd={},{}
    for m in range(1,485):
        e=o=acb(0)
        for z in reps(m):
            c,w=val(z)
            f=acb(z.conjugate())**n/m**(n//2)
            e+=c*f
            o+=w*f
        need(e.imag.contains(0) and o.real.contains(0),"reflection")
        if m==2:
            e=acb(e.real.intersection(t*(-1)**(n//4)))
        if not e.is_zero() or not o.is_zero():
            even[m]=e.real
            odd[m]=o.imag
    return even,odd

def make():
    key=draw()
    waves=[]
    tails=[]
    notes=[]
    for i in range(3):
        val,t=energy(i)
        rem,info=tail(val)
        tails.append(rem)
        notes.append(info)
        waves.append(signal(val,t,key["n"]))
    modes=sorted(waves[0][0])
    need(all(sorted(x)==modes for x,y in waves),"mode sets")
    plan=[weights(key,h) for h in key["ids"]]
    coeff=[]
    fees=[]
    for row in plan:
        total=sum(w for _,w,_,_ in row)
        signs=[(i,w,s*(-arb(1)/3 if both else 1)) for i,w,s,both in row]
        fee=sum(w*tails[i] for i,w,s in signs)/total
        centers=[]
        for m in modes:
            b=sum(w*acb(waves[i][0][m],s*waves[i][1][m]) for i,w,s in signs)
            term=b/(total*m**3*arb(m).sqrt())
            center=term.mid()
            fee+=abs(term-center)
            centers.append(center)
        coeff.append(centers)
        fees.append(fee)
    # No cross-reading correlation is assumed in the inversion.
    step=[cis(m) for m in modes]
    readings=[[] for row in plan]
    extra=0
    for j in range(-J,J+1):
        if j%32==0:
            powers=[z**j for z in step]
        else:
            powers=[u*v for u,v in zip(powers,step)]
        for arr,c in zip(readings,coeff):
            value=sum(u*v for u,v in zip(c,powers))
            q=[quant(value.real),quant(value.imag)]
            extra=max(extra,up(abs(value-disk(q))))
            arr.append(q)
    cost=[up(r) for r in fees]
    record("account",dict(tail=notes,point=cost,rounding=extra,modes=len(modes)))
    record("gas",dict(radius=max(cost)+extra,values=readings))
    print(notes,"grid allowance",max(cost)+extra,flush=True)

if __name__=="__main__":
    make()

"""Translated spatial measurements. The reader has no access to this module.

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
sys.path.insert(0,str(Path("../picard_completion").resolve()))
from field import *
from euler import prime
from functools import lru_cache
source.files=[("odd","even",2+1j)]
from secrets import SystemRandom

def norm(z):
    a,b=z
    return a*a+b*b

def mul(z,w):
    a,b=z
    c,d=w
    return a*c-b*d,b*c+a*d

def mod(z,l):
    # Real and imaginary fractions of z/l in [0,1).
    n=norm(l)
    a,b=mul(z,(l[0],-l[1]))
    return a%n,b%n

def field_data(l):
    n=norm(l)
    s=isqrt(n)
    residues={}
    for x in range(s+2):
        for y in range(s+2):
            residues[mod((x,y),l)]=(x,y)
    if len(residues)<n:
        for j in range(n):
            residues.setdefault(mod((j,0),l),(j,0))
    need(len(residues)==n,"residues")
    residues.pop((0,0))
    sq={mod(mul(b,b),l) for b in residues.values()}
    need(len(sq)*2==n-1 and mod((0,1),l) in sq,"quadratic parity")
    rows=[]
    for k,b in sorted(residues.items()):
        v,=[u for u in residues.values() if mod(mul(b,u),l)==mod((-1,0),l)]
        need(mod(mul(b,v),l)==mod((-1,0),l),"translation")
        rows.append((b,v,1 if k in sq else -1))
    return rows

@lru_cache(None)
def gauss(l):
    n=norm(l)
    roots=[acb(0,2*pi*j/n).exp() for j in range(n)]
    rows=field_data(l)
    def total(z,side):
        return sum(r[2]*roots[mod(mul(z,r[side]),l)[0]] for r in rows)
    unit=total((1,0),0)
    need(unit.imag.contains(0) and (unit.real**2).contains(n) and not unit.contains(0),"Gauss")
    @lru_cache(None)
    def weight(z,side):
        w=total(z,side)/unit
        need(w.imag.contains(0),"real")
        return w.real
    return weight

def cohort():
    labels=[]
    for a in range(1,11):
        for b in range(11):
            n=a*a+b*b
            if n<=113 and n%8==1 and (prime(n) or b==0 and prime(a) and a%4==3):
                labels.append((a,b))
    return labels

def waves(l):
    val,c2=source.energy(0)
    weight=gauss(l)
    both=[]
    for side in [0,1]:
        rows={}
        for m in range(1,485):
            x=arb(0)
            for w in source.reps(m):
                a,b=val(w)
                c=c2 if m==2 else a+b
                x+=c*weight((int(w.real),int(w.imag)),side)
            if not x.is_zero():
                rows[m]=x
        need(rows[1].contains(1),"unit")
        both.append(rows)
    return both

# A bound for the normalized base field after reducing to y>=1/sqrt(2).
def supremum():
    a=arb(1)/20
    need(2*pi*a.sin()>arb("0.30") and (66*a).exp()<28,"Bessel")
    # sqrt(y) exp(-.15 y) <= 2, .15/sqrt(2) > .1
    v=arb("-0.1").exp()
    bound=3*28*3*2*24/(1-v)**5
    need(bound<10**10,"base bound")
    return 10**10

def alias():
    # Absolute integral on each strip edge for the positive moment.
    w=arb(3)/5
    b=2*pi*w.cos()
    need(b>4 and 2**21>1,"strip")
    from math import factorial
    cost=2*10**46*(pi*factorial(20)*factorial(19)/2).sqrt()/b**21
    return (2*cost/((2*pi*w*N).exp()-1)).upper()

def enclose():
    # On the omitted large-height ends y or 1/(n y) >= 190.
    need(arb(10).exp()/113>190,"endpoint")
    e=10**50*190**20*arb(-1140).exp()/5
    need(e<arb("1e-100"),"ends")
    return arb("1e-100")

@lru_cache(None)
def radial(n):
    # Cache disjoint fundamental grids by denominator. Never rescale one moment
    # to obtain the other. The same nodes serve both signs of the integrand.
    r=arb(get("odd")["center"])
    K=kernel(r)
    freq={m:2*pi*arb(m).sqrt() for m in range(1,485) if any(source.reps(m))}
    rows=[]
    for j in range(0,10*N+1):
        if n!=1 and j==0:
            continue
        y=(arb(j)/N).exp()/n
        if y<1:
            continue
        need(y>=1,"grid boundary")
        entries={m:K(t*y) for m,t in freq.items()}
        rows.append((j,y,entries,reflect_error(y,0)))
    return rows

def logs(l):
    n=norm(l)
    cap=supremum()*arb(n).sqrt()
    positive=arb(0)
    negative=arb(0)
    covered=set()
    for side,co in enumerate(waves(l)):
        for j,y,entries,error in radial(n if side else 1):
            key=-j if side else j
            need(key not in covered,"mesh duplication")
            covered.add(key)
            F=y*sum(v*entries[m] for m,v in co.items())+arb(0,error)
            scale=(arb(20*key)/N).exp()
            positive+=F*scale
            negative+=F/scale
    for key in range(-10*N,10*N+1):
        if key not in covered:
            need(key<0 and (arb(-key)/N).exp()<n,"gap")
            scale=(arb(20*key)/N).exp()
            positive+=arb(0,(cap*scale).upper())
            negative+=arb(0,(cap/scale).upper())
    pad=alias()+2*enclose()
    def bins(x,cost):
        value=x/N+arb(0,cost.upper())
        need(value>0,"positive moment")
        z=16*value.log()/arb(2).log()
        return [int(z.lower().floor().unique_fmpz()),int(z.upper().ceil().unique_fmpz())]
    return [bins(positive,pad),bins(negative,pad*n**20)]

if __name__=="__main__":
    labels=cohort()
    if "--check" in sys.argv:
        key=list(map(tuple,get("secret")))
    else:
        key=labels[:]
        SystemRandom().shuffle(key)
    need(sorted(key)==labels,"cohort")
    record("secret",key if "--check" not in sys.argv else list(map(list,key)))
    obs=[]
    for i,l in enumerate(key):
        obs.append(logs(l))
        print("paired",i+1,flush=True)
    record("opening",obs)

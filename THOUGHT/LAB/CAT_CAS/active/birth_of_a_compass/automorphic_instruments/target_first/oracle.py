"""Twisted holomorphic cusp sources via T3 and the reciprocal residue filter.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: challenge rival primitive bases before paying for another observation
OFF-FRAME: scalar reflection bound, three character options, level-one eigenform and arbitrary reflected copies
"""
import sys,json
from pathlib import Path
from functools import cache
from math import isqrt
from flint import arb,acb,ctx,fmpz_poly
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"two_masks"))
from observe import signal,read,save,need,height,phasor,gamma
ctx.prec=208

from itertools import product
from secrets import SystemRandom
from hashlib import sha256
ctx.prec=232
N=1700


def roster():
    return [[k,i,d,q,s] for k,i,d,s in product((32,34),(-1,1),(30,105,144,195,221,255,288,432),(-1,1))
            for q in (1,3,4) if d%(q*q)==0]


def weights(row):
    k,side,d,q,sign=row
    m=d//(q*q)
    cs={1:arb(1),m:arb(sign)}
    for h in range(2,isqrt(m)+1):
        if m%h:
            continue
        cs[h]=arb(3 if sign==1 else 0)/11 if h*h==m else arb((-1)**h*(1+h%7))/11
        cs[m//h]=sign*cs[h]
    return cs


@cache
def basis(k,side):
    # q d/dq log(Delta/q) = -24 sum sigma_1(n) q^n.
    sig=[[0]*(N+1) for _ in range(3)]
    for j in range(1,N+1):
        for n in range(j,N+1,j):
            for a,v in enumerate((j,j**3,j**5)):
                sig[a][n]+=v
    coeff=[0,1]
    for n in range(2,N+1):
        z=-24*sum(sig[0][j]*coeff[n-j] for j in range(1,n))
        need(z%(n-1)==0,"integral")
        coeff.append(z//(n-1))
    delta=fmpz_poly(coeff)
    e4=fmpz_poly([1]+[240*u for u in sig[1][1:]])
    e6=fmpz_poly([1]+[-504*u for u in sig[2][1:]])
    g=delta.mul_low(e4.mul_low(e4 if k==32 else e6,N+1),N+1)
    a=g.mul_low(e6.pow_trunc(2,N+1),N+1)
    b=g.mul_low(delta,N+1)
    # The q^2 equation of T3 gives (a3+x b3)(a2+x)=a6+x b6.
    A=int(b[3])
    B=int(a[3]+b[3]*a[2]-b[6])
    C=int(a[3]*a[2]-a[6])
    disc=B*B-4*A*C
    need(A!=0 and disc>0 and isqrt(disc)**2!=disc,"simple irrational lines")
    x=(-B+side*arb(disc).sqrt())/(2*A)
    return [arb(0)]+[(arb(a[n])+x*int(b[n]))/(arb(n).sqrt()*n**(k//2-1))
                     for n in range(1,N+1)]



def time(p,j):
    return height(p,j) if j<=5 else arb("2.6")


@cache
def twist(k,q,line):
    x=basis(k,line)
    chi={1:[1],3:[0,1,-1],4:[0,1,0,-1]}[q]
    return [z*chi[n%q] for n,z in enumerate(x)]


@cache
def depleted(k,q,p,index):
    # At a ramified character prime the full twist is already depleted.
    t=time(p,index)
    s=acb(arb(1)/2,t)
    r=arb(k-1)/2
    m=p if q%p else 1
    h=2*arb.pi()/(q*m)
    g=(s+r).gamma()
    phase=(-1)**(k//2+(q>1))*acb(0,2*t*h.log()).exp()
    n=24*q*m+36
    x=h*n
    ratio=(arb(n+1)/n)**(k//2+1)*(-h).exp()
    need(x>k and ratio<1 and n<=N,"tail")
    err=2*(m+2)*n*x**(k//2)*(-x).exp()/((1-ratio)*abs(g))
    noise=arb(0,err.upper())
    bases=[twist(k,q,j) for j in (-1,1)]
    sums=[acb(0),acb(0)]
    for j in range(1,n):
        if not any(a[j]!=0 for a in bases) and j%(p*p):
            continue
        w=acb(j)**(-s)*acb(h*j).gamma_upper(s+r)
        dual=phase*w.conjugate()
        for i,a in enumerate(bases):
            z=a[j]
            if m>1:
                z=(arb(1)/p-int(j%p==0))*a[j]
                if j%(p*p)==0:
                    z+=(p-1)*a[j//(p*p)]
            sums[i]+=dual*z
            if m==1 or j%p:
                sums[i]+=a[j]*w
    return [v/g+acb(noise,noise) for v in sums]


def sample(row,req):
    k,side,d,q,_=row
    p,j=req
    t=time(p,j)
    poly=sum(c*acb(0,-t*arb(h).log()).exp() for h,c in weights(row).items() if h%p)
    z=depleted(k,q,p,j)[int(side==1)]*poly
    ticks=[int((x.mid()*10**24).floor().unique_fmpz()) for x in (z.real,z.imag)]
    need(abs(z-acb(*ticks)/10**24)<arb("1e-18"),"accuracy")
    return ticks


if __name__=="__main__":
    need(sha256(Path("PLAN.md").read_bytes()).hexdigest()=="ff5dc9a65d6ee2778f971003370c180cb31f55eb69e7055371e8ad0aad46d5fb","plan")
    if sys.argv[1:]==["init"]:
        keys=roster()
        SystemRandom().shuffle(keys)
        save("keys",keys,False)
    else:
        keys=read("keys")
        need(sorted(keys)==sorted(roster()),"roster")
        for line in sys.stdin:
            requests=json.loads(line)
            print(json.dumps([[sample(z,q) for q in qs] for z,qs in zip(keys,requests,strict=True)]),flush=True)

"""Private wave oracle. T3, product Delta and masked Mellin via additive translations.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale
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
N=500


def roster():
    records=[]
    for k,branch in product((28,30),(-1,1)):
        records.append([k,branch,1,1,0])
        for sign in (-1,1):
            records.extend([k,branch,d,sign,0] for d in (6,30,210,420))
            records.extend([k,branch,d,sign,1] for d in (36,225,420))
    return records


def weights(row):
    _,_,d,sign,dense=row
    cs={1:arb(1),d:arb(sign)}
    if dense:
        for h in range(2,isqrt(d)+1):
            if d%h:
                continue
            if h*h==d:
                cs[h]=arb(1+sign)/7
            else:
                cs[h]=arb((1+h%5)*(-1)**h)/7
                cs[d//h]=sign*cs[h]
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
    g=delta.mul_low(e4 if k==28 else e6,N+1)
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


def time(p,index,d):
    if index<5:
        return height(p,index)
    return (2*index-9)*arb.pi()/(2*arb(d).log())


@cache
def depleted(k,p,index,scale):
    # Both eigenlines share the integral kernel.
    t=time(p,index,scale)
    s=acb(arb(1)/2,t)
    r=arb(k-1)/2
    h=2*arb.pi()/p
    g=(s+r).gamma()
    phase=(-1)**(k//2)*acb(0,2*t*h.log()).exp()
    n=N+1
    x=h*n
    ratio=(arb(n+1)/n)**(k//2+1)*(-h).exp()
    need(x>k and ratio<1,"tail")
    err=2*(p+2)*n*x**(k//2)*(-x).exp()/((1-ratio)*abs(g))
    noise=arb(0,err.upper())
    bases=[basis(k,j) for j in (-1,1)]
    sums=[acb(0),acb(0)]
    for n in range(1,N+1):
        w=acb(n)**(-s)*acb(h*n).gamma_upper(s+r)
        dual=phase*w.conjugate()
        for i,a in enumerate(bases):
            z=(arb(1)/p-int(n%p==0))*a[n]
            if n%(p*p)==0:
                z+=(p-1)*a[n//(p*p)]
            sums[i]+=dual*z
            if n%p:
                sums[i]+=a[n]*w
    return [v/g+acb(noise,noise) for v in sums]


def sample(row,req):
    k,side,d,_,_=row
    p,index,trial=req
    t=time(p,index,trial)
    poly=sum(c*acb(0,-t*arb(h).log()).exp() for h,c in weights(row).items() if h%p)
    z=depleted(k,p,index,trial)[int(side==1)]*poly
    ticks=[int((x.mid()*10**24).floor().unique_fmpz()) for x in (z.real,z.imag)]
    need(abs(z-acb(*ticks)/10**24)<arb("1e-18"),"accuracy")
    return ticks


if __name__=="__main__":
    need(sha256(Path("PLAN.md").read_bytes()).hexdigest()=="2f0ee90790eef8550c83e82bec8985b8cdf51f24f4425f8e77e9ff41bb011240","plan")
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

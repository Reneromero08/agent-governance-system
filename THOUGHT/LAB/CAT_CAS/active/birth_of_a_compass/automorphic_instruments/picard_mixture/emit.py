"""Generate one interval packet from the two occupied lines with protected target modes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolate a second Picard line and test one angular projection on four branches
OFF-FRAME: certified full-level spectrum, supplied Hecke laws, resolved angular coefficients, exact symmetry sector
"""
from pathlib import Path
from hashlib import sha256
import json,sys
from fractions import Fraction
from flint import arb,acb,ctx
def need(ok,msg):
    if not ok:
        raise ValueError(msg)
def get(name):
    return json.loads(Path(name+".json").read_text())
def record(name,x):
    if "--check" in sys.argv:
        need(x==get(name),"drift "+name)
    else:
        with open(name+".json","x") as f:
            f.write(json.dumps(x,separators=(",",":"))+"\n")
ctx.prec,ctx.threads=448,1

Z=10**16
ctx.prec=160
def box(v):
    def ceil(x):
        return int((x*Z).upper().ceil().unique_fmpz())
    return [-ceil(-v),ceil(v)]
def unpack(z):
    return arb(z[0]).union(arb(z[1]))/Z
def rect(v):
    return [box(v.real),box(v.imag)]
def unrect(z):
    return acb(*map(unpack,z))

from math import isqrt
from secrets import SystemRandom
from functools import cache
from flint import acb_mat
sys.path.insert(0,str(Path("../picard_transport").resolve()))
import transport as tr
ctx.prec=176
R=(1,2,5,10)
S=(1,9,13,17)
grid=sorted([p*q for p in R for q in S]+[4,8,25,50])
forbid=(169,221,289)


def legal(n):
    return all(n%t for t in forbid)


def table(path,used):
    info=get(path)
    tab={(a,b):arb(l).union(arb(h))/info["scale"] for a,b,l,h in info["rows"] if legal(a*a+b*b)}
    def W(m):
        x,y=int(m.real),int(m.imag)
        n=x*x+y*y
        need(n<=484 and legal(n) and m==complex(x,y),"access")
        used.add(n)
        if not x*y or abs(x)==abs(y):
            return arb(0)
        return tab[max(abs(x),abs(y)),min(abs(x),abs(y))]*(1 if x*y*(abs(x)-abs(y))>0 else -1)
    C=tr.partner(W)
    # The full transport audit also consults prime squares. Only run the anchor.
    a=2+1j
    sq=(1+C(a*a)-C(5))/2
    cube=W(a**3)-3*C(a)**2+2
    need(C(1)==1 and sq>0 and sq.overlaps(cube),"anchor")
    d,checks=sq.sqrt(),dict(squared=box(sq))
    @cache
    def even(m):
        if abs(m)**2<96.5:
            return C(m)
        # 130 and 170 have a single factor 1+i. Its trace is the same on both branches.
        need(round(abs(m)**2) in [130,170],"long index")
        return C(1+1j)*C(m/(1+1j))
    def shell(n,angle,sign):
        need(legal(n),"held out")
        z=acb(0)
        for x in range(1,isqrt(n)+1):
            y=isqrt(n-x*x)
            if y*y+x*x==n:
                m=complex(x,y)
                phase=acb(x,-y)**4/n**2 if angle else acb(1)
                z+=(even(m)+sign*d*W(m))*phase
        return z
    return shell,checks["squared"]


def projection():
    # Two-sided Gaussian, integral normalization. Nonzero image gap >1/700.
    w=arb(7000)
    pi=arb.pi()
    need((arb(171)/170).log()/4>arb(1)/700 and 2*pi-arb(10**10).log()/4>arb(1)/700,"spacing")
    trunc=2*(-arb(121)/2).exp()/(11*(2*pi).sqrt())
    low=4*(-arb(50)).exp()+trunc
    tail=2*arb(10**10)**(-arb(5)/2)/5
    # At most sqrt(m) representatives in a quadrant, each <= sqrt(2)*m.
    error=170**5*(arb(2)*(2*low+2*tail)+2*arb("1e-20"))
    need(error<arb("1e-8"),"finite sampler")
    return box(error)


def make():
    if "--check" not in sys.argv and not Path("keys.json").exists():
        rng=SystemRandom()
        keys=[]
        for i in range(2):
            pair=[rng.randint(4,8),rng.randint(1,2)]
            rng.shuffle(pair)
            keys.append(pair)
        record("keys",keys)
    keys=get("keys")
    need(len(keys)==2 and all(min(z) in (1,2) and 4<=max(z)<=8 for z in keys),"draw")
    total=sum(map(sum,keys))
    used=set()
    tables=[table(p,used) for p in ("../picard_transport/odd","odd")]
    def vec(n,angle):
        return [f(n,angle,sgn) for f,_ in tables for sgn in (1,-1)]
    data={n:vec(n,4) for n in grid}
    weights=[arb(a)/total for pair in keys for a in pair]
    def mix(v,w):
        return sum(a*b for a,b in zip(v,w,strict=True))
    rad=arb(0,arb("1e-8").upper())
    packet={str(n):rect(mix(data[n],weights)+acb(rad,rad)) for n in grid}
    radial=[vec(n,0) for n in grid]
    need(all(mix(v,weights).overlaps(mix(v,[weights[j^1] for j in range(4)])) for v in radial),"radial")
    drop=[]
    for j in range(4):
        w=weights[:]
        w[j]=arb(0)
        det=acb_mat([[mix(data[u*v],w) for v in S] for u in R]).det()
        need(det.contains(0),"three-component control")
        drop.append(rect(det))
    need(len(packet)==20,"length")
    record("packet",packet)
    record("sensor",dict(used=sorted(used),d2=[x for f,x in tables],filter=projection(),
                         three=drop,radial=len(radial)))


if __name__=="__main__":
    make()

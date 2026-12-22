"""Switch the normalization column before dual closure.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer reflection partners and angular geometry without supplied pairings
OFF-FRAME: full Gaussian level, known norm dictionary, normalized Hecke laws, finite mixtures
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

T=Path("../picard_tail301").resolve()
sys.path[:0]=[str(Path("../picard_occupancy").resolve()),str(T)]
import verify as v
import proof301 as p
center=get(str(T/"centers301"))[2]
need(sha256((T/"centers301.json").read_bytes()).hexdigest()==v.PIN,"centers")


def propose():
    sys.path.insert(0,str(Path("../one_digit").resolve()))
    from levels240 import solve
    w,_=solve(center,34,76,448)
    a=w.coef[w.u**2+w.v**2<=900]
    a=a/max(abs(a))
    record("trial",dict(r=format(w.k.r,".16f"),coefficients=[format(x,".18f") for x in a]))


def include():
    ctx.prec=448
    d=get("trial")
    x=Fraction(d["r"])
    c=list(map(Fraction,d["coefficients"]))
    need(64<x<66 and len(c)==len(v.MODES) and max(map(abs,c))==1,"trial")
    r=v.ball(x)
    a=list(map(v.ball,c))
    mass=v.mass(r,a)
    peak,damage,l1,rem=v.boundary(r,a)
    fee=(l1+rem)/2
    need(mass>fee,"lift")
    err=(1+r*r)*fee/(mass-fee)
    need(err<1 and damage>arb(1)/10000,"residual or control")
    dist=v.up(err/125)+v.up(v.ball(abs(x-Fraction(center))))
    need(dist*10**9<v.SCALE,"inclusion")
    power=10 if dist*10**10<v.SCALE else 9
    return dict(scale=v.SCALE,center=center,distance=dist,power=power,peak=v.up(peak),
        damage=-v.up(-damage),wall=v.up(2*fee),mass=-v.up(-mass),lam=v.up(err))


def lower(r):
    def flux(y):
        q,f,g=v.initial(17,r,y)
        return ((y*g)**2+(r*r-(q*y)**2)*f*f)/2
    return sum((flux(y)-flux(y+1))/(16*68*arb.pi()**2*(y+1)**2) for y in (1,2,3)).sqrt()


def certify():
    inc=include()
    print("inclusion",inc,flush=True)
    k=inc["power"]
    ctx.prec=512
    anchor=p.MODES.index((17,4,1))
    p.MODES[0],p.MODES[anchor]=p.MODES[anchor],p.MODES[0]
    p.MS=[m for m,i,j in p.MODES]
    p.CAP=[p.isqrt(m)//2+1 for m in p.MS]
    p.IDS=list(range(p.L))
    inputs,panels,der,fees,shell,pair=p.geometry()
    A,_=p.equations(center,inputs,panels)
    duals=p.dual_fees(A,p.proposal(A),der,pair)
    info=p.close(duals,fees,shell,k)
    sup=info["supBound"]
    need(sup and sup<450 and info["feedback"]<p.Q,"closure")
    ratios=info["ratios"]
    table={(a,b):arb(lo).union(arb(hi))/p.Q for (_,a,b),(lo,hi) in zip(p.MODES[:p.L],ratios,strict=True)}
    old=get(str(T/"proof301"))["rows"][2]
    need(old["center"]==center and table[4,1]==1 and abs(table[2,1])>0,"anchors")
    for z,(lo,hi) in zip([(2,1),(3,2),(4,1)],old["bounds"][10-k]["ratios"],strict=True):
        need((table[z]/table[2,1]).overlaps(arb(lo).union(arb(hi))/p.Q),"ratio drift")
    excess=info["mass"]-sum(c*abs(u) for c,u in zip(fees,duals[0],strict=True))//(p.Q*p.W)
    motion=85*sup*sum(p.CAP[:p.L])*(p.Q//10**k)
    radius=excess+sup*info["feedback"]+motion
    floor=int(((lower(v.ball(Fraction(center)))-arb(85)/10**k)*p.Q).lower().floor().unique_fmpz())
    need(excess>=0 and 0<radius<2*floor,"isolation")
    out=dict(inclusion=inc,scale=p.Q,sup=sup,excess=excess,feedback=info["feedback"],
             motion=motion,radius=radius,norm_floor=floor)
    print("isolated",out,flush=True)
    record("occupied",out)
    record("odd",dict(center=center,scale=p.Q,rows=[[a,b,*z] for (_,a,b),z in zip(p.MODES[:p.L],ratios,strict=True)]))


if __name__=="__main__":
    if "--propose" in sys.argv:
        propose()
    else:
        certify()

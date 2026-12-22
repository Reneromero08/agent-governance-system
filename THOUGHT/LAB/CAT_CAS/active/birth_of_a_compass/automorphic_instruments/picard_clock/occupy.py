"""Fourth certificate using the original continuum checks and a recomputed template.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolate a fourth Picard line and calibrate a shared instrument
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

O=Path("../picard_occupancy").resolve()
T=Path("../picard_tail301").resolve()
sys.path[:0]=[str(O),str(T)]
import verify as v
import isolate as iso
import proof301 as p


INDEX=3

def propose():
    sys.path.insert(0,str(Path("../one_digit").resolve()))
    from levels240 import solve
    center=get(str(T/"centers301"))[INDEX]
    wave,_=solve(center,34,76,448)
    coef=wave.coef[wave.u**2+wave.v**2<=900]
    record("trial",dict(r=format(wave.k.r,".16f"),coefficients=[format(c,".18f") for c in coef]))


def include(center):
    ctx.prec=448
    d=get("trial")
    x=Fraction(d["r"])
    c=list(map(Fraction,d["coefficients"]))
    need(64<x<66 and len(c)==len(v.MODES) and c[0]==1 and max(map(abs,c))<=10,"trial")
    r=v.ball(x)
    a=list(map(v.ball,c))
    mass=v.mass(r,a)
    peak,damage,l1,rem=v.boundary(r,a)
    fee=(l1+rem)/2
    need(mass>fee,"lift")
    err=(1+r*r)*fee/(mass-fee)
    need(err<1 and damage>arb(1)/10000,"residual or control")
    dist=v.up(err/125)+v.up(v.ball(abs(x-Fraction(center))))
    need(dist*10**9<v.SCALE,"no inclusion")
    power=10 if dist*10**10<v.SCALE else 9
    return dict(scale=v.SCALE,center=center,distance=dist,power=power,peak=v.up(peak),
        damage=-v.up(-damage),wall=v.up(2*fee),mass=-v.up(-mass),lam=v.up(err))


def certify():
    need(sha256((T/"centers301.json").read_bytes()).hexdigest()==v.PIN,"centers")
    center=get(str(T/"centers301"))[INDEX]
    inc=include(center)
    print("inclusion",inc,flush=True)
    k=inc["power"]
    ctx.prec=512
    inputs,panels,der,fees,shell,pair=p.geometry()
    A,anchor=p.equations(center,inputs,panels)
    duals=p.dual_fees(A,p.proposal(A),der,pair)
    info=p.close(duals,fees,shell,k)
    row=get(str(T/"proof301"))["rows"][INDEX]
    need(row["center"]==center and anchor==row["projection"] and info==row["bounds"][10-k],"301")
    old=p.IDS
    try:
        p.IDS=list(range(p.L))
        allrows=p.close(duals,fees,shell,k)["ratios"]
    finally:
        p.IDS=old
    need([allrows[i] for i in old]==info["ratios"] and len(allrows)==171,"intervals")
    sup=info["supBound"]
    excess=info["mass"]-sum(c*abs(u) for c,u in zip(fees,duals[0],strict=True))//(p.Q*p.W)
    alpha=arb(6)/100
    y=1/arb(2).sqrt()
    t=2*arb.pi()*arb(5).sqrt()*y*alpha.sin()
    derivative=2*y*(66*alpha-t).exp()*(alpha*(arb.pi()/(2*t)).sqrt()+1/t)
    need(t>arb(1)/2 and derivative<85 and excess>=0 and info["feedback"]<p.Q,"template")
    motion=85*sup*sum(p.CAP[:p.L])*(p.Q//10**k)
    radius=excess+sup*info["feedback"]+motion
    lower=iso.lower(v.ball(Fraction(center)))-arb(85)/10**k
    floor=int((lower*p.Q).lower().floor().unique_fmpz())
    need(k==10 and sup<440 and 0<radius<2*floor,"isolation")
    out=dict(inclusion=inc,scale=p.Q,sup=sup,excess=excess,feedback=info["feedback"],
             motion=motion,radius=radius,norm_floor=floor)
    print("isolated",out,flush=True)
    record("occupied",out)
    record("odd",dict(center=center,scale=p.Q,rows=[[a,b,*z] for (_,a,b),z in zip(p.MODES[:p.L],allrows,strict=True)]))


if __name__=="__main__":
    if "--propose" in sys.argv:
        propose()
    else:
        certify()

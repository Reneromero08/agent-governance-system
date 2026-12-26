"""Integrate spatial translations. No local deletion polynomial in this path.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the predicted four Picard phase faces by spatial projection
OFF-FRAME: one occupied odd window and joint branch, full spatial chart, modular translation and scalar Mellin return
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../picard_translates").resolve()))
import spatial as s
from spatial import arb,acb,pi,need,noise,rect,unrect,get,record,ceil

PRIMES=[(2,1),(3,2),(4,1),(5,2)]
Q=[s.norm(a) for a in PRIMES]


def sampling():
    for offset in ("0",".375"):
        for m in range(16):
            yield arb(offset)+sum(2*pi*(1 if m>>i&1 else -1)/arb(q).log() for i,q in enumerate(Q))


def bound():
    need(max(map(abs,sampling()))<12,"angular range")
    need(2*pi*arb(".6").cos()>arb("4.8"),"strip")
    need((arb(34)/33)**8*(-arb("4.8")/arb(29).sqrt()).exp()<arb(".6"),"shell")
    mass=6*10**46*24*2**8/arb("4.8")**5
    edge=6*mass*(sum(j**3 for j in range(1,32))+3*32**3)
    alias=2*edge*arb("14.4").exp()/((2*pi*64*arb(".6")).exp()-1)
    need(arb(4).exp()>54,"end")
    end=100*10**46*2**8*54**5*arb(-324).exp()
    need(alias+end<arb("1e-20"),"budget")


def integrate(row,start,dt):
    centers=[acb(z.real.mid(),z.imag.mid()) for z in row]
    err=noise(dt*sum(abs(z-h) for z,h in zip(row,centers)))
    poly=s.acb_poly(centers)
    result=[]
    for t in sampling():
        z=acb(0,dt*t).exp()
        result.append(rect(poly(z)*z**start*dt+err+noise("1e-20")))
    return result


def audit(event,args):
    if event=="open":
        allowed={"../picard_transport/odd.json","../picard_pair/even.json","spatial.json"}
        if str(args[0]) not in allowed:
            raise PermissionError(str(args[0]))


if __name__=="__main__":
    sys.addaudithook(audit)
    bound()
    s.integrate=integrate
    kernel=s.kernel(arb(get(s.source.files[0][0])["center"]))
    table=s.groups(0)
    rows=[]
    for a in PRIMES:
        f,g,h=s.panel(a,kernel,table)
        if not rows:
            rows.append(f)
        else:
            need(all(unrect(u).overlaps(unrect(v)) for u,v in zip(rows[0],f)),"full")
        rows.extend([g,h])
        print(a,"complete",flush=True)
    record("spatial",rows)

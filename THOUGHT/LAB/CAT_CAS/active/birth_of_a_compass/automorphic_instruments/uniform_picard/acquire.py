"""Uniform clock from the translated spatial integral, independent of the solver.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a continuous frequency from projective spatial measurements on a uniform clock
OFF-FRAME: occupied Picard charts, calibrated real carrier, bounded quadratic response, signed clock
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path("../picard_faces").resolve()))
import spatial_run as base
from spatial_run import s,arb,get,record,unrect,need,pi
IDEALS=[(2,1),(3,2),(4,1),(5,2),(6,1)]


def sites():
    if sys.argv[1]=="train":
        return [arb(7)*(2*j-15)/20 for j in range(16)]
    return list(map(arb,("-7.11","6.12","9.43")))


def bound():
    need(max(map(abs,sites()))<12 and 2*pi*arb(".6").cos()>arb("4.8"),"strip")
    need(max(map(s.norm,IDEALS))==37,"extension")
    need((arb(34)/33)**8*(-arb("4.8")/arb(37).sqrt()).exp()<arb(".6"),"shell")
    need((pi*65/2).exp()*(pi*arb(37).sqrt()/arb("9.6")).sqrt()<arb("1e46"),"mass")
    mass=6*10**46*24*2**8/arb("4.8")**5
    edge=6*mass*(sum(j**3 for j in range(1,32))+3*32**3)
    alias=2*edge*arb("14.4").exp()/((2*pi*64*arb(".6")).exp()-1)
    need(arb(4).exp()>54,"end")
    end=100*10**46*2**8*54**5*arb(-324).exp()
    need(alias+end<arb("1e-20"),"budget")


def audit(event,args):
    if event=="open" and str(args[0]) not in {
            "../picard_transport/odd.json","../picard_pair/even.json",
            "../picard_registration/odd.json","../picard_registration/even.json",
            sys.argv[1]+".json"}:
        raise PermissionError(str(args[0]))


if __name__=="__main__":
    need(sys.argv[1] in ("train","test"),"mode")
    if sys.argv[1]=="test":
        need(Path("forecast.sha256").exists(),"predictions")
    sys.addaudithook(audit)
    bound()
    base.sampling=sites
    s.integrate=base.integrate
    out=[]
    for i in (0,6):
        radial=s.kernel(arb(get(s.source.files[i][0])["center"]))
        group=s.groups(i)
        rows=[]
        for a in IDEALS:
            f,g,h=s.panel(a,radial,group)
            if not rows:
                rows.append(f)
            else:
                need(all(unrect(x).overlaps(unrect(y)) for x,y in zip(rows[0],f,strict=True)),"full")
            rows.extend([g,h])
            print(i,a,"ok",flush=True)
        out.extend(rows)
    record(sys.argv[1],out)

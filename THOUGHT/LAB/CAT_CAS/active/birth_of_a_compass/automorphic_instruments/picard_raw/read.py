"""Guarded inversion of raw gas points and a local moment obstruction.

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

def window():
    d=fmpz_poly([1]*N)**8
    need(len(d)==2*J+1 and d(1)==N**8,"filter")
    return [arb(int(d[j]))/N**8 for j in range(len(d))]

def leakage():
    delta=(arb(17)/16).log()/8
    need(arb(10**9).log()/8<arb.pi()-delta and delta>0,"log spacing")
    return 3/(N*delta.sin())**8 + arb(2)/10**9

def extract(seq,radius,win):
    need(len(seq)==len(win),"grid")
    data=[disk(y)*w for y,w in zip(seq,win)]
    out=[]
    for m in targets:
        phase=cis(m).conjugate()
        value=acb(0)
        for j,a in enumerate(data,-J):
            u=phase**j if j%32==0 else u*phase
            value+=u*a
        err=radius+leakage()
        out.append((value+acb(arb(0,err.upper()),arb(0,err.upper())))*(m**3*arb(m).sqrt()))
    return out

def lower(z):
    return int((z*Z).lower().floor().unique_fmpz())

def analyze(row,rad,w):
    est=extract(row,rad,w)
    need(est[0].contains(1) and all(v.imag.contains(0) for v in est[1:5]),"normalization")
    x,y,z,t=[u.real for u in est[1:5]]
    var=1+y-x*x
    k=1
    answer=dict(shells=list(map(rect,est)),variance=box(var))
    if var>0:
        k=2
        pred=y*y+(x+z-x*y)**2/var-1-y
        gap=t-pred
        answer.update(prediction=box(pred),gap=box(gap),det=box(var*gap))
        if gap>0:
            k=3
    return dict(answer,floor=k)

def run():
    protect(["gas"],"floors")
    packet=get("gas")
    rad=arb(packet["radius"])/Z
    win=window()
    rows=[analyze(row,rad,win) for row in packet["values"]]
    shifted=[[x+Z//100,y] for x,y in packet["values"][0]]
    need(not extract(shifted,rad,win)[0].contains(1),"sham")
    record("floors",dict(sham_rejected=True,leak=up(leakage()),rows=rows))
    print("floors",[x["floor"] for x in rows],flush=True)

if __name__=="__main__":
    run()

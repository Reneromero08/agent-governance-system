"""Exhibit two integer tapes whose admissible worlds force incompatible answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh midpoint258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F

import numpy as np
from flint import arb,ctx
from atlas256 import EPS,split
from grade254 import load
from audit257 import factors,audit
from frame257 import ball
from run258 import products,coefficients
from observer258 import plan,observe,SCALE
from limits257 import BASE
from peel227 import need,lock,save,encoded,digest,mode


def common(h,n,p,b,worlds):
    # Generate one public transcript with an interval certificate for
    # EACH raw reply against BOTH exact product worlds.
    C = [coefficients(w) for w in worlds]
    freq = []
    for q in C[0]:
        if q==5 or not (C[0][q] or C[1][q]):
            continue
        f = (arb(q)/5).log()*ball(h)/2
        damp = (arb(5)/q)**3*(arb(5)/q).sqrt()
        v,w = [ball(t[q]/t[5])*damp for t in C]
        freq.append((f,v,w))
    out = []
    used = arb(0)
    def logmag(x,y):
        return (x*x+y*y).log()/2
    for j in range(n):
        r,s,u,v = arb(1),arb(0),arb(1),arb(0)
        for f,x,y in freq:
            t = j*f
            a,d = t.cos(),t.sin()
            r,s = r+x*a,s+x*d
            u,v = u+y*a,v+y*d
        lo,hi = logmag(r,s),logmag(u,v)
        value = int(((lo+hi)*SCALE/2+arb(1)/2).floor().unique_fmpz())
        raw = arb(value)/SCALE
        for z in (lo,hi):
            err = abs(z-raw)
            need(err<=ball(BASE/2**b),"Unsafe rounded reply")
            used = max(used,err)
        out.append(value)
    ceil_ticks = int((used*SCALE).upper().ceil().unique_fmpz())
    need(F(ceil_ticks,SCALE)<=BASE/2**b,"Raw cap")
    return dict(prime=p,depth=b,terms=len(freq),max_error_ticks=ceil_ticks,
                tape=out,binding=digest(encoded(out)))


def run():
    ctx.prec,ctx.threads = 192,1
    c = load("thin258.json")["design"]
    n,h = c["sites"],F(c["spacing"])
    sample = products()
    tapes = []
    for p,b,k in ((733,26,3),(3701,30,5)):
        row = (load("limits257.json")["rows"]["733"]["worlds"]["common"] if p==733
               else load("outer257.json")["rows"]["3701"]["doubled"])
        depth,cap = audit(split()[p],row,factors(),p==3701)
        need(depth==b+1 and cap+F(1,2*SCALE)<=BASE/2**b,"Pair cap")
        x,y = split()[p]
        for j,mult in enumerate((1,-1)):
            a,d = sample[k+j][x,y],sample[k+j][x,-y]
            t = a if p==733 else a-d
            need(t==mult*F(30001,10**6),"Opposite targets")
        tapes.append(common(h,n,p,b,sample[k:k+2]))
    bank = plan(c)
    packet = np.array([t["tape"] for t in tapes],dtype=np.int64).T.copy()
    # Deliberately ignore the depth gate to show why a numerical fit is
    # insufficient. Give both cases all 43 updates, at no extra site cost.
    inner,outer = observe(bank,packet,c["rounds"]["33"])
    for t,estimate in zip(tapes,[inner[733][0,0],outer[3701][1]],strict=True):
        q = int(round(estimate*10**12))
        residuals = [abs(F(q,10**12)-s*F(30001,10**6)) for s in (1,-1)]
        need(max(residuals)>EPS,"Impossible decision")
        t.update(forced_estimate_ticks=q,errors=list(map(str,residuals)),
                 guaranteed=False,action="abstain")
        print(t["prime"],t["depth"],t["terms"],t["max_error_ticks"],q,t["errors"])
    return dict(tapes=tapes,scale=SCALE,output_scale=10**12,sites=n)


if __name__=="__main__":
    write = mode()
    names = ("midpoint258.py","thin258.json","run258.py","observer258.py","bridge256.py",
             "limits257.json","outer257.json","audit257.py")
    src = {name:digest(lock(name)) for name in names}
    save("midpoint258.json",encoded(dict(inputs=src,**run())),write)

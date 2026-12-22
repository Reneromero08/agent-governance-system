"""One disjoint energy for calibration and sealed blind continuations.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrate an angular channel on an independent spectrum without counting its components
OFF-FRAME: full Gaussian arithmetic, normalized positive mixtures and shared harmonic access
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../picard_raw").resolve()))
from codec import *

import source
from secrets import SystemRandom
from functools import lru_cache

source.files.append(("odd","fourth",2+1j))
@lru_cache(None)
def basis(i):
    val,t=source.energy(i)
    return val,t,source.tail(val)[0]

def generate(n,rows):
    waves={}
    cs=[]
    costs=[]
    for row in rows:
        for i,w,s in row:
            if i not in waves:
                val,t,_=basis(i)
                waves[i]=source.signal(val,t,n)
        mset=sorted(waves[row[0][0]][0])
        if cs:
            need(mset==modes,"fixed supports")
        modes=mset
        total=sum(w for i,w,s in row)
        need(total>0 and all(w>0 and abs(s)<=1 for i,w,s in row),"weights")
        fee=sum(w*basis(i)[2] for i,w,s in row)/total
        c=[]
        for m in modes:
            v=sum(w*acb(waves[i][0][m],s*waves[i][1][m]) for i,w,s in row)
            b=v/(total*m**3*arb(m).sqrt())
            fee+=abs(b-b.mid())
            c.append(b.mid())
        costs.append(up(fee))
        cs.append(c)
    step=list(map(cis,modes))
    rounding=0
    tapes=[[] for row in rows]
    for j in range(-J,J+1):
        powers=[z**j for z in step] if j%32==0 else [a*b for a,b in zip(powers,step)]
        for out,c in zip(tapes,cs):
            z=sum(a*b for a,b in zip(c,powers))
            point=[quant(z.real),quant(z.imag)]
            out.append(point)
            rounding=max(rounding,up(abs(z-disk(point))))
    return dict(values=tapes,radius=max(costs)+rounding)

def instrument():
    # Only this physical setting is shared with the target.
    return get("../picard_raw/secret")["n"]

def calibration(key,j):
    p,q=key["bias"]
    need(2*abs(p)==q or 3*abs(p)==2*q,"imbalance")
    return generate(key["start"]+j*instrument(),[[(3,q,arb(p)/q)]])

def target(factor):
    key=get("../picard_raw/secret")
    rows=[]
    for h in key["ids"]:
        rows.append([(i,w,s*(-arb(1)/3 if split else 1)) for i,w,s,split in source.weights(key,h)])
    return generate(factor*key["n"],rows)

if __name__=="__main__":
    if "--check" in sys.argv:
        key=get("key")
    else:
        rng=SystemRandom()
        key=dict(start=4*rng.randint(1,37),order=rng.sample(range(3),3),
                 bias=rng.choice([[1,2],[-1,2],[2,3],[-2,3]]))
    need(sorted(key["order"])==[0,1,2] and key["start"] in range(4,149,4),"offset")
    record("key",key)
    rows=[calibration(key,j) for j in key["order"]]
    record("opening",dict(radius=max(r["radius"] for r in rows),values=[r["values"][0] for r in rows]))

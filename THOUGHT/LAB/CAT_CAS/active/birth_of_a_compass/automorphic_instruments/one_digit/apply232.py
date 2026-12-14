"""Retrospectively evaluate each shortest certified sparse design on the same character and Picard examples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh apply232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
import numpy as np
from flint import ctx,arb

from panel232 import lattice,wave
from peel227 import HERE,digest,need,encoded,save,mode
from grade232 import compare,REG

SRC = ("apply232.py","panel232.py","panel231.py","grade232.py","sparse232.json",
       "sparse232.py","grade232.json","angular229.py","peel227.py","lattice229.py",
       "picard230.py","produce230.py")


def forecast(logs,trial,t):
    # Independent, floating implementation of the declared rational rows.
    m = np.array(trial["m"])
    Q = np.array(trial["rows"],dtype=float)/1e12
    v = np.array(logs)/1e14
    z = np.exp(-1j*np.outer(4*m,np.angle([1+1j,2+1j,2-1j]))
               -(6+1j*t)*np.log(abs(np.array([1+1j,2+1j,2-1j]))))
    i,j = trial["pair"]
    def h(x,z):
        return -np.log(abs(1-x*z+z*z))
    variants = np.array([0*Q[0],Q[0],-Q[0],Q[1],-Q[1]])
    y = v[:,None,:]-np.log1p(9.5e-6*np.sign(variants))
    x = np.zeros((*y.shape[:2],2))
    pairs = z[:,1:]
    for _ in range(12):
        correction = h(x[:,:,None,:],pairs)-x[:,:,None,:]*pairs.real
        x = np.clip((y-correction.sum(axis=3))@Q.T,-2,2)
    adjusted = y-h(x[:,:,None,:],pairs).sum(axis=3)
    target = (adjusted[:,:,i]-adjusted[:,:,j])/2
    lo,hi = -2+0*target,2+0*target
    for _ in range(56):
        c = (lo+hi)/2
        up = h(c,z[i,0])-h(c,z[j,0])<2*target
        lo,hi = np.where(up,c,lo),np.where(up,hi,c)
    out = np.concatenate([((lo+hi)/2)[:,:,None],x],axis=2)
    need(np.isfinite(out).all(),"Invalid forecast")
    return np.rint(1e12*out).astype(np.int64).tolist()


def select(data):
    for k,rows in sorted(data["results"].items()):
        for t,r in sorted(rows.items(),key=lambda e:-int(e[0])):
            if r["ceiling"] is not None:
                trial = next(x for x in r["trials"] if x["passed"] and
                             4*max(map(abs,x["m"]))==r["ceiling"])
                yield int(k),int(t),trial


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {s:digest((HERE/s).read_bytes()) for s in SRC}
    data = json.loads((HERE/"sparse232.json").read_bytes())
    refs = json.loads((HERE/"grade232.json").read_bytes())["refs"]
    choices = list(select(data))
    sites = [(4*m,arb(t)/10**6) for k,t,r in choices for m in r["m"]]
    fresh = lattice(REG,sites)
    modes = wave(sites)
    signals = dict(fresh=fresh,primary=[x for x,y in modes],conjugate=[y for x,y in modes])
    rows = []
    start = 0
    for k,t,r in choices:
        measures = {}
        tick = (r["error"]+10**6-1)//10**6
        for name,v in signals.items():
            trial = forecast([x[start:start+k] for x in v],r,t/10**6)
            a = compare(trial,refs[name],[tick]*3)
            measures[name] = dict(digest=digest(encoded(trial)),hits=a["total"],open=a["open"],
                                  misses=a["miss"],over=a["above"],peak=a["peak"])
        start += k
        rows.append(dict(count=k,t=t,sites=[4*m for m in r["m"]],scores=measures))
        print(k,t,[(v["hits"],max(v["peak"])[0]/1e12) for v in measures.values()],flush=True)
    need(start==len(sites) and len(choices)==10,"Sweep size")
    save("apply232.json",encoded(dict(inputs=src,unit=10**12,readings=start,
                                     data_sha=digest(encoded(signals)),cases=rows)),write)


if __name__=="__main__":
    run(mode())

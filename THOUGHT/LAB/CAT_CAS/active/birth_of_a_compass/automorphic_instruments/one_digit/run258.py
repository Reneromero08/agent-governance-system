"""Generate independent forward challenges and seal predictions before grading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh run258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import json
from fractions import Fraction as F
from math import log
import numpy as np

from atlas256 import split
from observer258 import SCALE,NS,AT,plan,observe
from sample242 import seeds
from levels240 import solve
from picard230 import extend
from rerender251 import pack
from waves251 import kernel
from bridge256 import generate,coefficients
from thin258 import H,BASE
from peel227 import need,lock,digest,encoded,mode,save

PANEL = (73,89,97)
SOURCE = ("PLAN258.md","thin258.py","thin258.json","observer258.py","run258.py",
          "bridge256.py","sample242.py","levels240.py","picard230.py","rerender251.py",
          "dense251.txt","waves251.py","limits257.json","outer257.json")


def products():
    w,u = (generate(seed,F(0)) for seed in (258001,258002))
    u[2,1],u[2,-1] = F(1,10),F(-1,10)
    out = [w,u,{(x,y if x==y else -y):z for (x,y),z in w.items()}]
    # The paired adversaries are public calibrators. No labels enter observe().
    for p in (733,3701):
        x,y = split()[p]
        for sign in (1,-1):
            z = dict.fromkeys(w,F(0))
            a,b = (F(1,2),F(-1,2)) if p==733 else (F(2),F(-2))
            z[2,1],z[2,-1] = a,b
            z[x,y] = sign*F(30001,1000000 if p==733 else 2000000)
            z[x,-y] = z[x,y] if p==733 else -z[x,y]
            out.append(z)
    return out+[w|{(1,1):F(i)} for i in (2,-2)]


def generate_packet(n):
    # Full direct Gaussian product expansion. No decoder lift, no harmonic
    # interpolation, and a separate extended precision phasor calculation.
    data = [coefficients(w) for w in products()]
    D = np.longdouble
    ratio = np.array(NS,dtype=D)/5
    def cast(x):
        return D(str(x.numerator))/D(str(x.denominator))
    coeff = np.array([[cast(z[q]/z[5]) for z in data] for q in NS])
    coeff /= ratio[:,None]**D(3.5)
    clean = np.empty((n,len(data)),dtype=np.int64)
    for start in range(0,n,256):
        times = np.arange(start,min(n,start+256),dtype=D)*cast(H)
        theta = times[:,None]*np.log(ratio)/2
        u,v = np.cos(theta)@coeff,np.sin(theta)@coeff
        logs = np.log1p(2*u+u*u+v*v)/2
        clean[start:start+len(u)] = np.rint(logs*SCALE).astype(np.int64)
    need(np.array_equal(clean[:,0],clean[:,2]),"Conjugation control")
    return clean


def archive(A,B):
    # Same 76 odd-sector numerical lifts. Preserve every out-of-class case.
    a,b,ang,index,_ = kernel(64,4)
    levels = seeds()
    old = [list(map(int,l.split())) for l in lock("dense251.txt").splitlines()]
    need(len(old)==len(levels)==76,"Population")
    data = []
    for i,seed in enumerate(levels):
        raw,err = solve(seed,26,62,256)
        need(max(err)<1e-8,"Odd wave residual")
        tab = extend(raw,31,q=228)
        need(pack(tab,64,4,((i*37)%83-41)*log(2)).tolist()==old[i],"Panel drift")
        c = np.bincount(index,weights=ang*tab[a,b])
        need(c[0]!=0,"No anchor")
        data.append(c[1:]/c[0]*(5/np.asarray(NS))**3.5)
    x = np.array(data).T
    u,v = A@x,B@x
    raw = np.log1p(2*u+u*u+v*v)/2
    need(np.abs(raw).max()<3,"Archive packet")
    return np.rint(raw*SCALE).astype(np.int64)


def challenge(bank,config,clean,depth,mode):
    n = len(clean)
    packet = clean.copy()
    if mode:
        j = AT[abs(mode)]
        sign = np.where(bank[0][:,j]>=0,1,-1)*int(np.sign(mode))
        # Spend all but one tape tick on the raw perturbation.
        packet += sign[:,None]*(int(BASE*SCALE/2**depth)-1)
    before = digest(packet.tobytes())
    packet += SCALE
    inside,outer = observe(bank,packet,config["rounds"][str(depth)])
    packet -= SCALE
    need(before==digest(packet.tobytes()),"Raw loan")
    def quant(x):
        return np.rint(x*10**12).astype(np.int64).tolist()
    return dict(packet=before,depth=depth,sites=n,mode=mode,rounds=config["rounds"][str(depth)],
                inner={p:quant(v.T) for p,v in inside.items()},
                outer={p:quant(v) for p,v in outer.items()})


def run():
    config = json.loads(lock("thin258.json"))["design"]
    bank = plan(config)
    clean = generate_packet(config["sites"])
    stress = []
    for b,q in ((27,3665),(31,3701),(33,3701)):
        for k in (0,q,-q):
            case = challenge(bank,config,clean,b,k)
            stress.append(case)
        print("products",b,flush=True)
    # A single additional counterfactual replay, no new readings.
    moved = observe(bank,clean.copy(),config["rounds"]["27"])
    need(all(np.array_equal(np.rint(10**12*v.T),stress[0]["inner"][p])
             for p,v in moved[0].items()) and
         all(np.array_equal(np.rint(10**12*v),stress[0]["outer"][p])
             for p,v in moved[1].items()),"Raw gain")
    raw = archive(*bank[:2])
    observed = challenge(bank,config,raw,27,3665)
    observed["inner"] = {p:observed["inner"][p] for p in PANEL}
    observed.pop("outer")
    print("archive",len(observed["inner"][73]),flush=True)
    return dict(ticks=10**12,states=len(products()),loans=11,archive=observed,stress=stress)


if __name__=="__main__":
    write = mode()
    inputs = {k:digest(lock(k)) for k in SOURCE}
    save("sealed258.json",encoded(dict(inputs=inputs,**run())),write)

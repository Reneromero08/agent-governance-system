"""Add the exposed line and seek genuine two-wave opposition under each schedule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pin266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import numpy as np
from flint import acb,arb
from attacks264 import maximize
from angle264 import Family,objective
from joint266 import grade,kernel,read
from wire266 import packet
from cross266 import SRC as BASE
from grade254 import load,check
from peel227 import save,mode,need,digest,encoded,lock

SRC = BASE+("cross266.json","PIN266.md","pin266.py","attacks264.py")
S = 10**12


def stress(m,H,ids):
    X = np.c_[np.asarray([m.mat[i] for i in ids]),np.ones(len(ids))]
    G = np.asarray([[complex(v) for v in row] for row in H])
    options = []
    for k in list(range(9))+[255]:
        c = np.array([float(x) for x in objective(m.f,k)])
        x = maximize(X,c,list(range(len(ids))))
        w = np.rint(S*.999991*x).astype(np.int64)
        need(abs(w[:-1]).max()<=S and (abs(X@(w/S))<.9999911).all(),"Margin")
        M = np.real(complex(acb(0,-arb.pi()*k/256).exp())*G)
        d = w[:-1]/S
        slope = M@d
        mean = (S-abs(w[:-1]))*np.where(slope<0,-1,1)
        value = float((c+M@(mean/S))@d)
        options.append(dict(k=k,value=round(value*S),gain=int(w[-1]),
                            linear=round(float(c@d)*S),half=w[:-1].tolist(),mean=mean.tolist()))
    i = max(range(len(options)),key=lambda j:options[j]["value"])
    return dict(choices=options,selected=i,ids=ids)


def run():
    prev = load("cross266.json")
    check(prev["inputs"])
    f = Family()
    H = kernel(f.f)
    choices = [prev["selected"]]+[p["packet"] for b in prev["log"][-2:] for p in b["finalists"]]
    log,arms,valid,cache = [],[],[],{}
    def test(n,angles):
        key = (n,tuple(angles))
        if key not in cache:
            p = packet(f,ids,angles)
            a = grade(f,H,p["time"],p["proof"])
            s = a["summary"]
            k = len(log)
            log.append(dict(case=n,angles=angles,packet=p,check=a))
            if s["deliver"]:
                valid.append((s["count"],s["first"],s["joint"],k))
            cache[key] = (not s["deliver"],s["first"],s["joint"],k)
        return cache[key]
    for n,z in enumerate(choices):
        ids,a,_,_ = read(f,z["time"],z["proof"])
        need(len(ids)==(93,92,92,91,91)[n],"Schedules")
        arms.append(stress(f,H,ids))
        if n==0:
            r = test(n,a)
            need(all(log[r[-1]]["packet"][field]==z[field] for field in ("time","proof")),
                 "Compressed control")
            continue
        for initial in ([3,5,64,192,2],[3,5,64,192,2,1,4,6]):
            current = list(initial)
            while current and not test(n,current)[0]:
                opt = min((test(n,current[:j]+current[j+1:])[:3],j) for j in range(len(current)))
                if opt[0][0]:
                    break
                current.pop(opt[1])
    sites,cost,upper,i = min(valid)
    win = log[i]
    packet0 = {k:win["packet"][k] for k in ("time","proof")}
    summary = dict(sites=sites,first=cost,upper=upper,index=i,case=win["case"],
                   angles=win["angles"],checks=len(log),linear=sum(len(t["packet"]["trace"]) for t in log),
                   proposals=50,counts=sorted(set(v[0] for v in valid)))
    print("Selected",summary,flush=True)
    return dict(arms=arms,trials=log,selected=packet0,summary=summary)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("pin266.json",encoded(dict(inputs=src,**run())),write)

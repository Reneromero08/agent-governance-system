"""Choose conditional adversaries against a pivot and four paid lists.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grant266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import numpy as np
from repair266 import Designer,run_lp,B,D,H,SAFE,SRC as BASE
from grade254 import load,check
from joint266 import read
from prices264 import Family
from peel227 import lock,encoded,save,mode,need,digest

SRC = BASE+tuple("""
grant266.py PAID266.md repair266.json bare265.json whole265.json
wire266.json joint266.py codec265.py
""".split())


def prefixes():
    p = load("wire266.json")["packets"][-1]
    ids,k,rows,_ = read(Family(),p["time"],p["proof"])
    prices = dict(zip(ids,rows[5+k.index(3)],strict=True))
    old = load("whole265.json")["arms"]["active"]["answer"]
    pivot = [1,3,12,13,14,15,16,17]
    return {**{str(j):[j] for j in pivot},"old":old,"design":ids[:7],
            "spectral":list(range(7)),
            "heavy":sorted(ids,key=lambda j:(-abs(prices[j]),j))[:7]}


def constrained(m,U,P):
    mask = U.copy()
    mask[:,P] = 0.
    v,_,log = run_lp(m.g,m.G,mask,np.r_[m.g,-B],set(P)|m.warm)
    if v is not None and v[-1]>0:
        x = v[:-1]/v[-1]
        for scale in (1.,.999998,.99998,.9998,.998):
            q = np.rint(np.clip(x,-143,143)*(D*scale)).astype(np.int64)
            q[:-1] = q[:-1].clip(-D,D)
            z = m.A@q
            if max(abs(z[P]))>SAFE:
                continue
            violation = np.stack((z-SAFE,-z-SAFE))
            ok = violation>0
            surplus = int(m.c@q)-H
            if surplus<=0 or not ok.any():
                break
            rate = float(np.min((surplus*U[ok])/violation[ok]))
            return dict(**log,paid=P,q=q.tolist(),budget=round(rate*D),shrink=str(scale))
    return dict(paid=P,q=None,solver=log)


def run():
    t = load("repair266.json")
    check(t["inputs"])
    m = Designer(t["angle"])
    need(digest(m.A.tobytes())==t["rows"],"Row identity")
    U = m.capacity(t["paths"]["feedback"]["points"])
    trials = {}
    for label,P in prefixes().items():
        r = constrained(m,U,P)
        print("Paid",label,r.get("budget"),flush=True)
        trials[label] = r
    return dict(trials=trials)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("grant266.json",encoded(dict(inputs=src,**run())),write)

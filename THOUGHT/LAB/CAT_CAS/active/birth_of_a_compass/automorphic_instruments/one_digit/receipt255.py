"""Bind the shared-mask lower bound to three conditional Lean checks and the measured menu.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh receipt255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import lcm
from pathlib import Path

from grade255 import load,check,U,P,N,NOISE
from window255 import full,MENU
from menu255 import colder,cooler
from transfer252 import D,angle
from theory194 import proof
from peel227 import need,encoded,mode,save,digest,lock


def replay():
    checks = proof("WindowMenu",("common","unique","bill"))
    data = load("menu255.json")
    six = load("six255.json")
    for x in (data,six,load("window255.json")):
        check(x["inputs"])
    cert = data["obstruction"]
    vs = [colder(full(MENU["quarter"]))[0],cooler()[0]]
    a = [w for rows in vs for w in rows[:3]]
    coeff = list(map(F,cert["coefficients"]))
    k = lcm(*(x.denominator for x in coeff))
    mask = [(1 if t>=0 else -1)*k for t in vs[0][3]]
    for x,w in zip(coeff,a,strict=True):
        mask = [v-int(k*x)*t for v,t in zip(mask,w,strict=True)]
    size = int(cert["divisor"])
    need(digest(encoded(mask))==cert["mask"] and max(map(abs,mask))==size>0,"Mask")
    factor = F(NOISE,2*D*size)/abs(angle((7,2),64)[0])
    for rows,gap in zip(vs,cert["move_ticks"],strict=True):
        dots = [sum(v*t for v,t in zip(mask,w,strict=True)) for w in rows]
        need(all(sum(w)==0 for w in rows) and dots[:3]==[0]*3,"Three cancellations")
        need(int(factor*abs(dots[-1])*U)-1==gap>60000000000,"Uniqueness")
    minima = []
    for i,(r,s) in enumerate(zip(data["rows"],six["rows"],strict=True)):
        sigma,b = r["action"]
        need(r["id"]==s["id"]==i and s["pilot"]["raw"]==[r["quote"]]*2,"Pilot")
        cost = r["cold"] if sigma==5 else s["cost"]
        need(cost["upper"]==b and cost["tiers"][b]["upper"]<=3*U//100,"Upper")
        need(len(r["trials"])==5 and all(t["verdict"]["state"]=="pass" for t in r["trials"]),"Trial")
        if b:
            paired = r["attack"]
            need(paired["depth"]==b-1 and len(paired["both"])==2 and all(
                x["best"]>3*U//100 for x in paired["both"]),"Shared failure")
        minima.append(b)
    need(len(minima)==76 and sorted(minima)==68*[0]+6*[1]+2*[5],"Classes")
    need(N*sum(minima)==data["extra"]==24560 and
         N*(len(minima)+sum(b>0 for b in minima))==data["readings"]==128940,"Bill")
    return dict(proof=checks,actions=data["counts"],bits=data["extra"],readings=data["readings"])


if __name__=="__main__":
    write = mode()
    details = replay()
    print(details)
    pins = {f:digest(lock(f)) for f in ("menu255.py","menu255.json","six255.json",
            "window255.json","theory194.py","transfer252.py")}
    for name in ("receipt255.py","WindowMenu.lean"):
        pins[name] = digest(Path(name).read_bytes())
    save("receipt255.json",encoded(dict(inputs=pins,**details)),write)

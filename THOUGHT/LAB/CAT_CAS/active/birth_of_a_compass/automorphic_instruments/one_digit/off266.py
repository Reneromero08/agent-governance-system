"""Seal selected signed ticks separately from challenge-only columns.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh off266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import arb
from off265 import control
from sites262 import Frame
from double261 import ball,E,SCALE
from grade254 import load,check
from peel227 import save,mode,need,digest,encoded,lock

SRC = tuple("""
off266.py PIN266.md pin266.py pin266.json off265.py pick266.py direct266.py
sites262.py double261.py grade254.py peel227.py
""".split())
SEEDS = (266127,266143)
GAINS = (F(-5,8),F(1,8))
S = 10**12


def worlds(f,arm,centered):
    u = arm["choices"][arm["selected"]]
    h = F(u["gain"],S)
    v = u["half"]
    m = [0]*len(v) if centered else u["mean"]
    need(all(abs(a)+abs(b)<=S for a,b in zip(v,m,strict=True)),"Box")
    return [({p:ball(E*F(a+s*b,S)) for p,a,b in zip(f.ps,m,v,strict=True)},s*h*E)
            for s in (1,-1)]


def tick(y):
    x = int((SCALE*y+arb(1)/2).floor().unique_fmpz())
    need(-2**62<=x<2**62,"Wire")
    return x


def log(row,v,gain):
    g,ph = row
    return abs(g+sum(t*ph[p] for p,t in v.items())).log()+ball(gain)


def columns(t):
    f = Frame()
    bank = {}
    arms = []
    for q in t["arms"]:
        for j in q["ids"]:
            if j not in bank:
                bank[j] = f.sensor(j)
        both = []
        for centered in (False,True):
            z = worlds(f,q,centered)
            common = []
            for j in q["ids"]:
                a,b = [log(bank[j],v,g) for v,g in z]
                n = tick((a+b)/2)
                need(max(abs(y-arb(n)/SCALE).upper() for y in (a,b))<ball(E),"No common tick")
                common.append(n)
            both.append(common)
        arms.append(both)
    i = t["summary"]["case"]
    ids = t["arms"][i]["ids"]
    cols = []
    for seed,gain in zip(SEEDS,GAINS,strict=True):
        v,rng = control(f,seed)
        cols.append([tick(log(bank[j],v,gain)+ball(E*F(rng.choice((-99,99)),100)))
                     for j in ids])
    cols.insert(1,[n+SCALE//2 for n in cols[0]])
    cols.extend(arms[i])
    return dict(instrument=t["selected"],columns=cols),arms


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    t = load("pin266.json")
    check(t["inputs"])
    public,all_pairs = columns(t)
    save("off266.json",encoded(public),write)
    save("stress266.json",encoded(dict(inputs=src,public=digest(encoded(public)),columns=all_pairs)),write)

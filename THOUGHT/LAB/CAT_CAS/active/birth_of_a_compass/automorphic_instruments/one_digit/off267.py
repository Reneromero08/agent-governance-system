"""Present fresh columns, one three-wave challenge and six known controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh off267.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from off266 import tick,log,ball,E,SCALE,Frame,control
from grade254 import load,check
from peel227 import save,encoded,need,mode

SEEDS = (267019,267037)
GAINS = (F(-3,8),F(1,4))


def run():
    a = load("aim267.json")
    check(a["inputs"])
    f = Frame()
    ids = a["ids"]
    bank = [f.sensor(j) for j in ids]
    cols = []
    for seed,g in zip(SEEDS,GAINS,strict=True):
        v,rng = control(f,seed)
        cols.append([tick(log(b,v,g)+ball(E*F(rng.choice((-99,99)),100))) for b in bank])
    cols.insert(1,[t+SCALE//2 for t in cols[0]])
    waves = []
    for side in a["worlds"]:
        v = {p:ball(E*F(x,a["unit"])) for p,x in zip(f.ps,side[:-1],strict=True)}
        waves.append([log(b,v,E*F(side[-1],a["unit"])) for b in bank])
    cols.append([tick((min(u)+max(u))/2) for u in zip(*waves,strict=True)])
    for name in ("off266.json","shared266.json"):
        t = load(name)
        need(t["instrument"]==load("device267.json"),"Different instrument")
        cols.extend(t["columns"])
    need(len(cols)==10 and all(len(col)==92 for col in cols),"Counts")
    return dict(columns=cols)


if __name__=="__main__":
    save("off267.json",encoded(run()),mode())

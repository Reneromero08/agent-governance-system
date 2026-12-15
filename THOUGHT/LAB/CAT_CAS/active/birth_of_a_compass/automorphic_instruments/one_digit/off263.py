"""Supply off-center constructed controls and a gain translation with no extra levels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh off263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from random import Random
from flint import arb
from sites262 import Frame
from double261 import E,SCALE,ball
from grade254 import load
from peel227 import lock,digest,encoded,save,need,mode

SRC = ("PICK263.md","pick263.py","off263.py","sites262.py","double261.py","offer262.py",
       "opt263.json","grade254.py","peel227.py")
SEEDS = (263017,263033)
GAINS = (F(3,8),F(-5,8))


def control(f,seed):
    rng = Random(seed)
    v = {p:ball(E*F(rng.choice((-4,-3,3,4)),4)) for p in f.ps}
    return v,rng


def run():
    ids = load("opt263.json")["arms"][0]["schedule"]
    f = Frame()
    records = []
    for seed,gain in zip(SEEDS,GAINS,strict=True):
        v,rng = control(f,seed)
        values = []
        for j in ids:
            g,phi = f.sensor(j)
            true = abs(g+sum(t*phi[p] for p,t in v.items())).log()+ball(gain)
            x = true+ball(E*F(rng.choice((-99,99)),100))
            tick = int((SCALE*x+arb(1)/2).floor().unique_fmpz())
            need(abs(arb(tick)/SCALE-true)<ball(E),"Outside interval")
            values.append(tick)
        records.append(values)
    records.insert(1,[z+SCALE//2 for z in records[0]])
    need(all(-2**62<=v<2**62 for r in records for v in r),"63-bit reading")
    return dict(packets=records,schedule=digest(encoded(ids)))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("off263.json",encoded(dict(inputs=src,**run())),write)

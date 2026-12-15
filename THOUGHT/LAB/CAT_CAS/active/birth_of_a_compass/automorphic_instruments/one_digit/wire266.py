"""Transmit equation subsets for three schedules without using wave responses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wire266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from angle264 import Family,fit,objective
from basis265 import price,put
from grade254 import load,check
from peel227 import mode,save,encoded,need,digest,lock
import numpy as np

SRC = tuple("""
wire266.py PLAN266.md JOINT266.md swap265.json basis265.py codec265.py
pick264.py prices264.py angle264.py sites262.py jet263.py grade254.py peel227.py
""".split())
ANGLES = (3,5,2,4)


def packet(m,ids,angles=ANGLES):
    m.extend(ids)
    bank = np.asarray([m.mat[j] for j in ids])
    text = put(len(angles),4)+"".join(put(t,8) for t in angles)
    time = put(len(ids),9)+"".join(put(j,14) for j in ids)
    trace = []
    for c in m.targets+[objective(m.f,k) for k in angles]:
        q = np.asarray([float(x) for x in c])
        w,issues = fit(bank,q)
        bits,_,r = price(m,ids,c,w)
        text += bits
        trace.append(dict(**r,issues=issues,length=len(bits)))
    print(len(ids),len(text),[r.get("reason","ok") for r in trace],flush=True)
    return dict(time=time,proof=text,trace=trace)


def run():
    t = load("swap265.json")
    check(t["inputs"])
    m = Family()
    ids = t["selected"]["ids"]
    packets = [packet(m,ids)]
    for j in (5365,7679):
        ids = [k for k in ids if k!=j]
        packets.append(packet(m,ids))
    return packets


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("wire266.json",encoded(dict(inputs=src,packets=run())),write)

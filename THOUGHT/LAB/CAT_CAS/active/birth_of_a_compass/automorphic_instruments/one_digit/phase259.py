"""Seal off-line real, imaginary and phase forecasts from the same log readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh phase259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
import numpy as np
from grade254 import load
from tube259 import estimate,TICKS,SIGMAS,TIMES,B,release
from observer258 import NS,plan,SCALE
from observer259 import base,short_row
from sample259 import expansion,panel,ticks,direct,dust,H
from peel227 import save,mode,need,lock,digest,encoded

SOURCE = ("PHASEPLAN259.md","tube259.py","phase259.py","sealed259.json","thin258.json",
          "sample259.py","observer259.py","observer258.py","short259.json","major259.py")


def generate(n):
    step = np.longdouble(H.numerator)/H.denominator
    coef = expansion(panel())
    return np.vstack([ticks(direct(np.arange(j,j+256)*step,coef)) for j in range(0,n,256)])


def observer(bank,packet,envelope):
    coef = base(bank,packet)[0]
    u = np.log(np.asarray(NS,dtype=float)/5)/2
    result = []
    for s in SIGMAS:
        for t in TIMES:
            wave = 1+np.exp((7-float(s)-1j*float(t))*u)@coef
            for i,z in enumerate(wave):
                x,y = int(round(z.real*TICKS)),int(round(z.imag*TICKS))
                flags = release(x,y,envelope["rows"][str(s)]["error"])
                result.append([str(s),str(t),i,x,y,*flags])
    return result


def run():
    envelope = estimate()
    design = load("thin258.json")["design"]
    schedule = load("short259.json")["rows"]
    bank = plan(design)
    clean = generate(design["sites"])
    answers = {}
    # Only raw packets, fixed public banks and envelope enter observer().
    # Earlier predictions and reference coefficients are never passed.
    for tag in (0,4001,-4001,4481,-4481):
        packet = clean.copy()
        if tag:
            p = abs(tag)
            row = short_row(p,schedule[str(p)]["use"],bank,design["L"])
            packet += np.sign(tag)*(SCALE+np.where(row>=0,1,-1)*dust(B))[:,None]
        answers[tag] = dict(input=digest(packet.tobytes()),records=observer(bank,packet,envelope))
        print(tag,len(answers[tag]["records"]),flush=True)
    for r in load("sealed259.json")["short"]:
        need(answers[r["attack"]]["input"]==r["input"],"Changed packet")
    return dict(ticks=TICKS,envelope=envelope,answers=answers)


if __name__=="__main__":
    create = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("phase259.json",encoded(dict(inputs=src,**run())),create)

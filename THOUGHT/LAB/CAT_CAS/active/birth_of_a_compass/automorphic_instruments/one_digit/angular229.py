"""Recover three Gaussian weights from log magnitudes without access to the lattice characters.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh angular229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

import json
import math

import numpy as np

from peel227 import HERE, digest, encoded, lock, mode, need, save

FIRST = (0,40,80)
RETURN = FIRST+(120,)
DESIGNS = {"half":(FIRST+(60,),3),"return":(RETURN,3),
           "seven":(RETURN+(71,142,213),6),
           "eight":(RETURN+(286,572,858,1144),6)}
FIT = ((1,1),(2,1),(2,-1),(3,0),(3,2),(3,-2))
STEPS = 16
TICKS = 10**14
PLAN = ("ANGULAR_PLAN229.md","angular229.py","lattice229.py","budget229.py")
N = 48


def design(sites,k):
    p = np.array([complex(a,b) for a,b in FIT[:k]])
    t = np.pi*np.array(sites)/(60*math.log(math.sqrt(5)))
    z = np.exp(-12j*np.angle(p)-(6+1j*t[:,None])*np.log(abs(p)))
    a = np.column_stack([np.ones(len(sites)),z.real])
    B = np.linalg.solve(a.T@a,a.T)
    need(abs(B@a-np.eye(k+1)).max()<1e-9,"Projection failed")
    return B[1:],z


def decode(y,L,z):
    need(y.shape==(len(z),) and np.all(np.isfinite(y)),"Transcript")
    x = np.zeros(z.shape[1])
    for _ in range(STEPS):
        residual = -np.log(abs(1-z*x+z*z)).sum(axis=1)-z.real@x
        x = np.clip(L@(y-residual),-2,2)
    return x[:3]


def forecast(row):
    y = np.array(row)/TICKS
    need(y.shape==(8,),"Reading count")
    out = {}
    for n in ("return","eight"):
        L,z = design(*DESIGNS[n])
        for sign in ((0,1,-1) if n=="eight" else (0,)):
            name = n+{0:"",1:"_plus",-1:"_minus"}[sign]
            values = y[:len(z)]-np.log1p(sign*9.5e-6*np.sign(L[1]))
            out[name] = [format(v,".12f") for v in decode(values,L,z)]
    return out


def run(write):
    src = {n:digest(lock(n)) for n in PLAN}
    raw = (HERE/"readings229.json").read_bytes()
    src["readings229.json"] = digest(raw)
    d = json.loads(raw)
    need(tuple(d["sites"])==DESIGNS["eight"][0] and d["scale"]==TICKS,"Sites")
    need(len(d["rows"])==N and len({tuple(r) for r in d["rows"]})==N,"Grid size")
    rows = [forecast(r) for r in d["rows"]]
    result = encoded(dict(inputs=src,rows=rows))
    save("forecast229.json",result,write)
    print("Forecast",digest(result))


if __name__=="__main__":
    run(mode())

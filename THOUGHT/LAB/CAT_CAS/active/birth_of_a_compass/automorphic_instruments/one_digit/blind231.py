"""Fit one transcript at a time using only its nominal positions and a fixed magnitude perturbation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh blind231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""


import json

import numpy as np
from flint import ctx

from angular229 import decode,TICKS
from drift231 import reader,points
from peel227 import HERE,digest,mode,encoded,save,lock,need


def forecast(logs,L,z,sign):
    need(len(logs)==len(z),"Single transcript")
    y = np.array(logs)/TICKS-np.log1p(sign*9.5e-6*np.sign(L[1]))
    return [round(float(x)*10**12) for x in decode(y,L,z)]


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {k:digest(lock(k)) for k in ("blind231.py","drift231.py","drift231.json",
                                      "angular229.py","panel231.py","POSITION_PLAN231.md","peel227.py")}
    raw = (HERE/"panel231.json").read_bytes()
    src["panel231.json"] = digest(raw)
    data = json.loads(raw)
    need(data["ticks"]==TICKS,"Resolution")
    need(all(src[k]==v for k,v in data["inputs"].items() if k in src),"Input drift")
    tables = json.loads(lock("drift231.json"))["tables"]
    inputs = dict(fresh=data["fresh"],primary=[a for a,b in data["pairs"]],
                  conjugate=[b for a,b in data["pairs"]])
    out = {}
    for name,blocks in data["index"].items():
        L,z = reader(*points(name))
        need(np.array_equal(np.sign(L[1]),tables[name]["direction"]),"Noise pattern")
        def apply(v,block):
            conditions = (0,) if block in ("clean","contrast") else (-1,1)
            return [forecast([v[i] for i in ix],L,z,e) for ix in blocks[block] for e in conditions]
        out[name] = {p:{key:[apply(v,key) for v in rows] for key in blocks} for p,rows in inputs.items()}
    data = encoded(dict(inputs=src,unit=10**12,predictions=out))
    save("blind231.json",data,write)
    print("Sealed forecasts",digest(data))


if __name__=="__main__":
    run(mode())

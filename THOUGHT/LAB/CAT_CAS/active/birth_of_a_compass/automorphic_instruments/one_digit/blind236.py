"""Record both orientation conventions without access to reference labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh blind236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

import json
from bound235 import load
from read236 import observe
from peel227 import mode,save,digest,lock,need

SRC = ("panel236.json","panel236.py","read236.py","blind236.py","bound236.json",
       "panel235.json","bound235.json","read235.py","bound235.py","peel227.py")
SETS = ("replay","balanced","ordinary","picard")


def packets(d,old,k):
    for i,r in enumerate(d[k]):
        if k=="replay":
            a,b = old["fault"][i]
            yield [a,[v[:2] for v in b],[v[2:] for v in b],r]
        else:
            yield r


def run(write):
    src = {p:digest(lock(p)) for p in SRC}
    d,old = load("panel236.json"),load("panel235.json")
    data = dict(inputs=src)
    readers,options = load("bound235.json")["readers"],load("bound236.json")["options"]
    for pressure in (False,True):
        store = {}
        for k in SETS:
            store[k] = [[observe(r,readers,options,pressure,b) for b in (False,True)]
                        for r in packets(d,old,k)]
            need(len(store[k])==dict(replay=96,balanced=96,ordinary=48,picard=220)[k],"Count")
            print(pressure,k,len(store[k]),flush=True)
        data["pressure" if pressure else "clean"] = store
    raw = (json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode("ascii")
    save("blind236.json",raw,write)
    print(digest(raw))


if __name__=="__main__":
    run(mode())

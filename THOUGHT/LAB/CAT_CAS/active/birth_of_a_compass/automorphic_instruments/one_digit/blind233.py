"""Compare two angular frames on one standard and read sign certificates on separate states.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh blind233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
from fractions import Fraction as Q
from flint import ctx
from angular229 import TICKS
from search232 import SCALE
from blind232 import setup,predict
from peel227 import HERE,digest,encoded,lock,mode,need,save

U = 10**18
# Verified separately by instrument233.budget, rounded outward.
PILOT = 562*U//1000
SRC = ("ANCHOR_PLAN233.md","blind233.py","panel233.py","instrument233.json",
       "blind232.py","search232.py","angular229.py","peel227.py")


def sign(v,r):
    return int(v>r)-int(v< -r)


def compare_anchor(a_tick,b_tick,limit):
    # If the clean error is at most limit, the true gap is at least
    # |a-b|-2*limit. Require that every noisy estimate clears 2*limit too.
    return sign((a_tick-b_tick)*U,6*limit*SCALE)


def standard(logs):
    lo,hi = logs
    gap = Q(3237*(lo-hi),2*TICKS)
    return sign(gap*U,3*PILOT),round(gap*SCALE)


def calibrate(x,ops,limit):
    # Alice emits a sign, or refuses. Bob gets only this bit and his own pair.
    v = predict(x[:8],ops)[0]
    msg = compare_anchor(v[1],v[2],limit)
    trials = []
    for y in (x[8:],x[8:][::-1]):
        local,z = standard(y)
        trials.append(dict(local=local,estimate=z,correction=local*msg))
    return dict(alice=v,message=msg,trials=trials)


def read_bob(values,r):
    t = r["height"]
    raw = sum(w*(values[t,-m]-values[t,m]) for m,w in r["row"])
    gap = Q(raw,2*TICKS*SCALE)
    b = r["bounds"]
    return [round(gap*SCALE),sign(gap*U,b["radius"]),
            sign(gap*U,b["radius"]+b["pressure"])]


def apply(values,bit):
    if bit==0:
        return None
    return [[bit*x for x in row] for row in values]


def trial(x,ops,layout,filters,anchors):
    first = predict(x[:8],ops)[:5]
    results = []
    for j,s in enumerate((1,-1)):
        values = {(t,s*m):v for (t,m),v in zip(layout,x[8:],strict=True)}
        readings = [read_bob(values,r) for r in filters]
        bits = [a["trials"][j]["correction"] for a in anchors]
        calibrated = [apply(readings,bit) for bit in bits]
        results.append(dict(raw=readings,corrected=calibrated))
    return dict(alice=first,bob=results)


def run(write):
    ctx.prec,ctx.threads = 256,1
    src = {s:digest(lock(s)) for s in SRC}
    raw = (HERE/"panel233.json").read_bytes()
    src["panel233.json"] = digest(raw)
    panel = json.loads(raw)
    need(panel["ticks"]==TICKS and all(src[k]==v for k,v in panel["inputs"].items() if k in src),
         "Provenance")
    data = json.loads(lock("instrument233.json"))
    ops = setup(data["alice"]["design"])
    limit = data["alice"]["bounds"]["history"][-1]+10**6
    anchors = [calibrate(x,ops,limit) for x in panel["anchors"]]
    print("Anchor messages and factors",[(a["message"],[t["correction"] for t in a["trials"]])
                                         for a in anchors],flush=True)
    groups = dict(fresh=panel["fresh"],primary=[a for a,b in panel["pairs"]],
                  conjugate=[b for a,b in panel["pairs"]])
    out = {}
    for name,rows in groups.items():
        out[name] = [trial(x,ops,panel["bob"],data["bob"],anchors) for x in rows]
    packed = encoded(dict(inputs=src,unit=SCALE,anchors=anchors,groups=out))
    save("blind233.json",packed,write)
    print("Sealed forecasts",digest(packed))


if __name__=="__main__":
    run(mode())

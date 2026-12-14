"""Bound three nested probes of 3+2i at an exact zero of the 2+i response.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bound235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

import json
from flint import arb,ctx

from instrument233 import budget
from peel227 import HERE,digest,encoded,lock,mode,need,save

# Integer coefficients scaled by 10^12. Each larger filter reuses its prefix.
PRIME = (3,2)
POWER = 33
SCALE = 10**12
LOG = 10**14
ROWS = (
    ((93,77,125),((-2484288864839100,),(-1707725043483486,-800770284009334),
                  (-992807211296438,-842214068418237,-644497802727917)),(160,118,94)),
    ((157,74,80),((-2310817061925026,),(-1694234223933757,-642028538596112),
                  (-1264670669184820,-851134290634022,-690569932907676)),(198,85,63)))
SRC = ("bound234.json","instrument233.json","instrument233.py","search232.py",
       "height231.py","bound232.py","budget229.py","peel227.py")


def height():
    return (2*POWER*arb.pi())/arb(5).log()


def pins(*files):
    return {p:digest((HERE/p).read_bytes()) for p in files}


def load(name):
    return json.loads((HERE/name).read_bytes())


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {f:digest(lock(f)) for f in SRC}
    src.update(pins("bound235.py"))
    t = height()
    need(abs((t*arb(5).log()/2).sin())<arb("1e-48"),"Notch")
    x = load("bound234.json")["designs"]
    cross = {abs(m) for f in load("instrument233.json")["bob"][6:] for m,w in f["row"]}
    readers = []
    for i,(ms,rows,caps) in enumerate(ROWS):
        xx = {s:x[s]["readers"][i] for s in x}
        sites = {v["m"] for v in xx.values()}|set(ms)
        need(not sites&cross,"Absolute index collision")
        cross.update(sites)
        y = []
        for j,(r,c) in enumerate(zip(rows,caps,strict=True),1):
            need(len(r)==j,"Prefix")
            cost = budget(t*1000,PRIME,list(zip(ms[:j],r,strict=True)))
            need(cost["radius"]+2*10**6<c*10**15,"Gap ceiling")
            y.append(dict(weights=r,cap=c*10**9,budget=cost))
            print(i,j,cost["radius"],c*10**15)
        readers.append(dict(x=xx,ms=ms,y=y))
    save("bound235.json",encoded(dict(inputs=src,unit=SCALE,log=LOG,frequency=POWER,
                                      readers=readers)),write)


if __name__=="__main__":
    run(mode())

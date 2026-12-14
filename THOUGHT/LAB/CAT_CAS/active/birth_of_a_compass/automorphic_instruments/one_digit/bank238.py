"""Open the remaining six probes after the signed decisions are sealed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bank238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from flint import ctx
from pilot238 import GROUPS,sites,prefix,cases,flip,coded,compact
from panel233 import lattice
from panel234 import hide
from bound235 import load,pins
from peel227 import lock,need,digest,save,mode


def run(write):
    ctx.threads,ctx.prec = 1,192
    src = pins("bank238.py","pilot238.json","register238.json","pilot238.py",
               "panel236.json","bound236.json","panel233.py","panel234.py")
    need(digest(lock("pilot238.json"))==src["pilot238.json"],"Commit predictions first")
    pilot = load("pilot238.json")
    need(pilot["inputs"]==pins(*pilot["inputs"]),"Changed plan")
    seed = pilot["seed"]
    ds = load("bound236.json")["options"]
    out = {}
    for k in GROUPS:
        idx = [j for j in range(8) if j not in prefix(k)]
        raw = lattice(list(cases(seed,k)),sites(ds,idx))
        batch = []
        for i in range(96):
            def column(t,j):
                v = hide(seed,k+str(i)+".z"+str(j),[r[2*t:2*t+2] for r in raw[3*i:3*i+3]])
                return coded(v,flip(seed,k,i))
            batch.append([column(t,j) for t,j in enumerate(idx)])
        out[k] = batch
        print(k,len(batch),flush=True)
    out["picard"] = [[b[j] for j in range(8) if j not in prefix("picard")]
                     for a,x,y,b in load("panel236.json")["picard"]]
    raw = compact(dict(inputs=src,bank=out))
    save("bank238.json",raw,write)
    print(digest(raw))


if __name__=="__main__":
    run(mode())

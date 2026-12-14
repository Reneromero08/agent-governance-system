"""Predict rank collisions from pairs of source packets before testing triples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pairs239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from itertools import combinations,permutations
from flint import ctx

from bound235 import load,pins
from common236 import feasible,overlap
from read236 import axes,zlist,UNIT
from review238 import band
from wave239 import PAID
from peel227 import need,mode,save,encoded

PLAN = "MIX_PLAN239.md"
SRC = (PLAN,"pairs239.py","common236.py","read236.py","read235.py","bound235.json",
       "bound236.json","wave239.py","low_wave239.json","high_wave239.json",
       "low_binding239.json","high_binding239.json","review238.py")


def raw():
    return load("low_wave239.json")["lifts"]+load("high_wave239.json")["lifts"]


def mixed():
    return [t for t in combinations(range(32),3) if t[0]<16<=t[2]]


def pair_test(rows,stress):
    readers,opts = load("bound235.json")["readers"],load("bound236.json")["options"]
    ax,ay = axes([r[:8] for r in rows],readers[0],stress)
    x,y = axes([r[8:16] for r in rows],readers[1],stress)
    strips = []
    for k,j in enumerate(PAID):
        d = opts[j]
        obs = zlist([r[16+2*k:18+2*k] for r in rows],d,stress)
        strips.append([band(d,u//UNIT) for u in obs])

    def match(i,j,a):
        return feasible(overlap(x[i],ax[a]),overlap(y[j],ay[a]),tuple(c[j] for c in strips))

    need(all(match(i,i,i) for i in range(len(rows))),"Invalid single packet")
    # Exchange y along with both associated mixed reports. Alice may follow
    # either x or y. The rank maps from y to both columns stay identical.
    return [(i,j,a,b) for i,j in combinations(range(len(rows)),2)
            for a,b in permutations((i,j)) if match(i,j,a) and match(j,i,b)]


def predict(swaps,sets):
    edges = {(i,j) for i,j,a,b in swaps}
    return [k for k,t in enumerate(sets) if any(p in edges for p in combinations(t,2))]


def run(write):
    ctx.threads,ctx.prec = 1,192
    out = {}
    for key in ("nominal","stress"):
        swaps = pair_test(raw(),key=="stress")
        for label,n in (("low",0),("high",16)):
            old = load(label+"_binding239.json")["stats"][key]["scores"]["pair"]["failures"]
            need(old==predict(swaps,combinations(range(n,n+16),3)),"Prior explanation")
        hits = predict(swaps,mixed())
        out[key] = dict(swaps=swaps,forecast=hits)
        print(key,swaps,len(hits))
    save("pairs239.json",encoded(dict(inputs=pins(*SRC),results=out)),write)


if __name__=="__main__":
    run(mode())

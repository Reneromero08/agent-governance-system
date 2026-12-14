"""Search for indistinguishable sources, then price every first experiment in a two-draw game.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, seek a change invisible to incumbent searches and measure the value of an informative order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a two-draw finite identity model of partial search
"""
from itertools import product
from math import comb
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent/"learning_which_comparisons_count"
sys.path[:0] = [str(ROOT.parent),str(PREV)]
from geometry import digest,envelope,open_record,transition,check
from counting import masks,pick
from rank_orders import order

POLICY = "bd1a32352db4688cfec57aef16a188c8b5908f6468fd4699fccedc448b8b74d5"
ARMS = list(product(range(8),repeat=2))+[(8,8)]
KIND = "compass.silent_change.v1"


def coverage(m):
    data = open_record((PREV/"order.holo").read_bytes(),POLICY,"compass.partial_order.v1")
    learned = data["data"]["study"]["learned"]
    check(learned["model"]==[1,3],"Missing coverage rule")
    x,y = comb(m,2),comb(m,3)
    i,j = 3*x//5,y//7
    incumbent = tuple(pick(learned["code"],x,y,i,j))
    legacy = [ARMS.index(t) for t in ((0,0),incumbent,(8,8))]
    L = [masks(m,2,k,i) for k in range(9)]
    R = [[sum(1<<j0 for j0 in t) for t in order(m,3,k,j,0x7f4a7c15)] for k in range(9)]
    found = [{a^b for a,b in product(L[p],R[q]) if not a&b} for p,q in ARMS]
    universe = set(masks(m,5,0,comb(m,5)))
    invisible = sorted(universe-set.union(*(found[k] for k in legacy)))
    universal = sorted(set.intersection(*(found[k] for k in legacy)))
    return dict(m=m,stored=i,probes=j,legacy=legacy),found,invisible,universal


def select(response,d):
    # The controller knows the two candidate distributions but not the
    # source drawn. The only subsequent observation is one outcome bit.
    def choose(w,z):
        return max((w*a+z*b,-k) for k,(a,b) in enumerate(response))
    options = []
    for k,(p,q) in enumerate(response):
        hit,yes = choose(p,q)
        miss,no = choose(d-p,d-q)
        options.append([d*(p+q)+hit+miss,p+q,k,-yes,-no])
    return max(options),max(options,key=lambda r:(r[1],r[0])),options


def find(m,trials=1000):
    shape,found,blind,shared = coverage(m)
    rng = Random(52917+m)
    d = 8
    counts = dict(equal=0,different=0,sacrifice=0)
    first = None
    if len(blind)<12 or len(shared)<2:
        return dict(shape=shape,blind=len(blind),shared=len(shared),counts=counts,first=None)
    for trial in range(trials):
        common = rng.sample(shared,2)
        holes = rng.sample(blind,12)
        sources = [common+holes[:6],common+holes[6:]]
        output = [[sum(t in mask for t in s) for s in sources] for mask in found]
        check(all(output[k]==[2,2] for k in shape["legacy"]),"Legacy signal")
        optimal,greedy,options = select(output,d)
        static = 2*d*greedy[1]
        tag = ("sacrifice" if optimal[0]>greedy[0] else
               "different" if optimal[0]>static else "equal")
        counts[tag] += 1
        if tag=="sacrifice" and first is None:
            first = dict(trial=trial,sources=sources,response=output,optimal=optimal,
                         greedy=greedy,static=static,options=options,denominator=2*d*d)
    return dict(shape=shape,blind=len(blind),shared=len(shared),counts=counts,first=first)


def generate():
    return [find(k) for k in range(9,15)]


def main(mode):
    check(mode in ("check","record"),"Invalid mode")
    study = generate()
    data = dict(study=study,model=POLICY,program=digest((ROOT/"silent.py").read_bytes()))
    raw = envelope(KIND,data,[transition({},data,"preserve_both_sources",0)],
                   "which order to test before committing the last decision")
    check(open_record(raw,digest(raw),KIND)==data,"Failed to preserve source families")
    path = ROOT/"sources.holo"
    if mode=="record" and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Different sources")
    for z in study:
        print(z["shape"],z["blind"],z["shared"],z["counts"],
              (z["first"] and (z["first"]["trial"],z["first"]["optimal"],z["first"]["greedy"])))
    print("sources.holo",digest(raw))


if __name__=="__main__":
    main(*sys.argv[1:])

"""Predict the required ordered questions over all eighteen consecutive prefix lengths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh lengths212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import sqrt

from band212 import check, committed, finish, options, pins, require
from choose188 import blind_map
from choose210 import distance
from gas_gap208 import PRIMES, point
from menu210 import CUTOFF, SITES

LEVELS = tuple(range(11,29))
SRC = ("lengths212.py","LENGTHS212.md","reflect212.py","choose188.py","choose210.py","gas_gap208.py",
       "gas196.py","menu210.py","reflection.json","predictions.json")


def segments(levels, cuts):
    require(list(cuts) == sorted(set(cuts)) and set(cuts) <= set(levels[:-1]), "Invalid cuts")
    start = levels[0]
    groups = []
    for cut in (*cuts,levels[-1]):
        groups.append((start,cut))
        if cut != levels[-1]:
            start = levels[levels.index(cut)+1]
    return groups


def plan(matrix, levels):
    require(sorted(set(levels)) == list(levels) and len(levels) >= 2 and len(matrix) == len(SITES)
            and all(len(line) == len(levels) and min(line) >= 0 for line in matrix), "Menu dimensions")
    sites, worst = {}, {}
    for k,a in enumerate(levels):
        value = [line[k] for line in matrix]
        for i,b in enumerate(levels[k:], k):
            value = [min(v,line[i]) for v,line in zip(value,matrix,strict=True)]
            j = max(SITES,key=value.__getitem__)
            sites[a,b] = j
            worst[a,b] = value[j]
    minimal = []
    for (a,b),v in worst.items():
        if v < 1:
            ka,kb = levels.index(a),levels.index(b)
            if a == b or min(worst[levels[ka+1],b],worst[a,levels[kb-1]]) >= 1:
                minimal.append((a,b))
    return sites,worst,minimal


def greedy(failures,levels):
    # A sorted witness records (left endpoint, right endpoint, packet).
    items = sorted(failures,key=lambda t:(t[1],-t[0],t[2]))
    single = [list(t) for t in items if t[0] == t[1]]
    if single:
        return dict(singletons=single,cuts=None,packing=None)
    cuts, packing = [], []
    for a,b,i in items:
        if not cuts or cuts[-1] < a:
            require(a<b and (not packing or packing[-1][1] <= a), "Overlapping witnesses")
            cuts.append(levels[levels.index(b)-1])
            packing.append([a,b,i])
    require(all(any(a<=c<b for c in cuts) for a,b,_ in items), "Missed interval")
    return dict(singletons=[],cuts=cuts,packing=packing)


def analysis(tables,levels):
    rows = [plan(t,levels) for t in tables]
    failed = [(a,b,i) for i,(_,_,bad) in enumerate(rows) for a,b in bad]
    excluded = sorted({i for a,b,i in failed if a==b})
    full = greedy(failed,levels)
    restricted = greedy([t for t in failed if t[2] not in excluded],levels)
    def score(cuts):
        blocks = segments(levels,cuts)
        values = [min(w[x] for x in blocks) for _,w,_ in rows]
        return dict(passed=sum(q>=1 for q in values),failed=[i for i,q in enumerate(values) if q<1],
                    floor=str(min(values)),ratio=sqrt(min(values)),cuts=list(cuts))
    trial = [score([c]) for c in levels[:-1]]
    best = max(trial,key=lambda r:(r["passed"],Q(r["floor"])))
    exact = score(levels[:-1])
    require(exact["failed"] == excluded == score(restricted["cuts"])["failed"], "Wrong packing")
    answers = [dict(sites=[[a,b,site] for (a,b),site in s.items()],bad=list(map(list,bad))) for s,w,bad in rows]
    return dict(answers=answers,full=full,restricted=restricted,exact=exact,best=best,no=score([]),single=trial)


def predict(job):
    fit,wave = job
    require(not wave["abstained"], "No wave")
    w = fit["answers"]["61"]["weights"]
    products = [point(w[:n]) for n in LEVELS]
    return [[distance(p[j],r)/CUTOFF for p in products] for j,r in enumerate(wave["ratios"])]


def run(args):
    committed("predictions","reflection")
    src = pins(*SRC)
    d = check("reflection.json")
    require(tuple(d["primes"][:28]) == PRIMES and d["budgets"] == [52,61], "Prime order")
    jobs = list(zip(d["rows"],check("predictions.json")["rows"]["fixed"],strict=True))
    tables = blind_map(predict,jobs,args)
    report = analysis(tables,LEVELS)
    for key in ("no","best","exact","full","restricted"):
        print(key,report[key])
    finish("lengths.json",src,args.write,levels=LEVELS,primes=PRIMES,
           tables=[[[str(v) for v in line] for line in mat] for mat in tables],report=report,
           scope="Predicted actions for every interval. Alternative design frozen before reading the gas ratios.")


if __name__ == "__main__":
    run(options(__doc__))

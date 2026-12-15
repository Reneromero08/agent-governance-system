"""Test a shared packet across all five previously graded prime directions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh joint254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from pathlib import Path

from audit252 import refined57
from cube254 import certify,lookup
from grade254 import load,prices,score
from guard254 import choose
import observer254 as obs
from peel227 import digest,encoded,lock,mode,need,save

TARGETS = (13,17,29,37,41)
SOURCES = ("grades252.json","refine252.json","audit252.py","grades253.json","grades254.json",
           "guard254.py","guard254.json","cube254.py","grade254.py","observer254.py",
           "dense251.txt","transfer252.py","coverage253.py","envelope253.py","precision252.py")


def references():
    old = load("grades252.json")["rows"]
    more = load("grades253.json")["rows"]
    new = load("grades254.json")["rows"]
    refined = refined57()
    out = []
    for i,(x,y,z) in enumerate(zip(old,more,new,strict=True)):
        r = {p:x[str(p)]["reference"] for p in TARGETS[:3]}
        if i==57:
            for p,pair in refined.items():
                need(all(a<=c<=d<=b for (a,b),(c,d) in zip(r[p],pair,strict=True)),"Refinement")
                r[p] = pair
        need(y["id"]==z["id"]==i,"Identity")
        out.append(dict(r)|{37:y["reference"],41:z["ref"]})
    return out


def analyze(tape,ref,p):
    # Preceding policy quotes the old row. Assess the whole price interval
    # certified for all pilots, not only the logged random choices.
    bounds = prices(obs.Instrument(tape,p,"local"))["switch"]
    r = obs.Instrument(tape,p,"full")
    table = certify(tape,ref,r)
    lo,hi = table["lower"],table["upper"]
    clean = score(obs.point(tape,p,"full"),ref)
    witness = table["tiers"][lo-1]["witness"] if lo else None
    return dict(prices=bounds,lower=lo,upper=hi,clean=clean,prior_failure=witness,
                safe_error=table["tiers"][-1]["upper"] if hi is not None else None)


def run(write):
    # A retrospective cost analysis only. The guard rule never inspects
    # reference values and uses the same menu at every target.
    bank = {p:choose(p) for p in TARGETS}
    need(list(bank[41][0])==load("guard254.json")["weights"],"Original projection")
    refs = references()
    data = [list(map(int,line.split())) for line in lock("dense251.txt").splitlines()]
    old = obs.projection
    obs.rows.cache_clear()
    try:
        obs.projection = lambda p: bank[p][0]
        rows = []
        for i,(x,ref) in enumerate(zip(data,refs,strict=True)):
            tests = {p:analyze(x,ref[p],p) for p in TARGETS}
            upper = [t["upper"] for t in tests.values()]
            needed = max(t["lower"] for t in tests.values())
            bought = [max(t["prices"][i] for t in tests.values()) for i in (0,1)]
            rows.append(dict(level=i,tests=tests,lower=needed,
                             upper=max(upper) if None not in upper else None,prices=bought))
    finally:
        obs.projection = old
        obs.rows.cache_clear()
    need(len(rows)==76,"Archive")
    def total(entries):
        return dict(lower=sum(t["lower"] for t in entries),
                    upper=sum(t["upper"] for t in entries)
                        if all(t["upper"] is not None for t in entries) else None,
                    covered=sum(lookup(t,t["prices"][0])=="pass" for t in entries),
                    minus_one=sum(lookup(t,max(0,t["prices"][0]-1))=="pass" for t in entries),
                    price=[sum(t["prices"][j] for t in entries) for j in (0,1)])
    summary = {str(p):total([r["tests"][p] for r in rows]) for p in TARGETS}
    summary["joint"] = total(rows)
    print(summary,flush=True)
    pins = {k:digest(lock(k)) for k in SOURCES}
    pins["joint254.py"] = digest(Path(__file__).read_bytes())
    design = {p:v[1]["chosen"] for p,v in bank.items()}
    save("joint254.json",encoded(dict(inputs=pins,summary=summary,design=design,rows=rows)),write)


if __name__=="__main__":
    run(mode())

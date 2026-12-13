"""Compare all seven binary messages on three numerical panels while retaining exclusions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pool212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band212 import check,finish,options,pins,require
import band210
from choose212 import partition
import digitbase
from gas_gap208 import CUTS
from menu210 import matrix
from cover210 import advice
from decision212 import table

SRC = ("pool212.py","choose212.py","decision212.py","cover210.py","menu210.py","gas_gap208.py",
       "decisions.json","choices.json","enclosures.json","results.json")


def earlier():
    data = band210.check("cover.json")
    proof = band210.check("ambiguity.json")
    require(proof["lengths"]==list(CUTS) and proof["padded"]["minimal"]==[[25,28]],"Prior obstruction")
    rows = []
    for row in data["rows"]:
        key = [row["band"],row["index"]]
        require(key!=[210,17],"Reference quarantine")
        record = dict(key=key,blind=[],best=[],possible=[])
        for c,test in enumerate(row["advice"]):
            verdict = test["best"]
            require(verdict==(key!=[210,26] or (c>>1)&1==1),"Prior witness")
            record["best"].append(verdict)
            record["possible"].append(verdict)
            record["blind"].append(test["blind"])
        rows.append(record)
    require([sum(r["key"][0]==b for r in rows) for b in (208,210)]==[33,31],"Prior population")
    for item in data["codes"]:
        for k in ("blind","best"):
            require([r["key"] for r in rows if not r[k][item["code"]]]==item[k],"Misread evidence")
    return rows


def run(write):
    src = dict(pins(*SRC),**digitbase.pins("t210_cover.json","t210_ambiguity.json","band210.py"))
    rows = earlier()
    new = check("decisions.json")["rows"]
    excluded = [[210,17]]
    for t,p,r in zip(new,check("choices.json")["rows"],check("enclosures.json")["rows"],strict=True):
        key = [212,t["index"]]
        require(t["index"]==r["index"] and t["packet"]==r["packet"],"Reordered")
        if not t["reference_ok"] or not t["available"]:
            excluded.append(key)
            continue
        d = t["padded"]
        record = dict(key=key,blind=[],best=[],possible=[])
        for c in range(8):
            z = advice(table(r,"padded"),matrix(p),c)
            require(z["blind"]==(Q(d["scores"]["code"+str(c)])>=1) and
                    z["best"]==(Q(d["optimum"][c])>=1),"Different split")
            record["blind"].append(z["blind"])
            record["best"].append(z["best"])
            record["possible"].append(c in d["viable_codes"])
        rows.append(record)
    n = len(rows)
    require(len({tuple(r["key"]) for r in rows})==n and n+len(excluded)==65+len(new),"Bad population")
    report = []
    for c in range(8):
        item = {k:[r["key"] for r in rows if not r[k][c]] for k in ("blind","best","possible")}
        require(all((x in item["best"]) and (x in item["blind"]) for x in item["possible"]),"Contradiction")
        report.append(dict(code=c,groups=[[CUTS[i] for i in group] for group in partition(c)],**item))
    floor = [c for c,d in enumerate(report) if not d["blind"]]
    ceiling = [c for c,d in enumerate(report) if not d["possible"]]
    print("All",n+len(excluded),"usable",n,"excluded",excluded,"joint blind",floor,"possible",ceiling)
    for d in report:
        print(d["code"],"misses",d["blind"],"intrinsic",d["possible"])
    finish("pool.json",src,write,n=n,admissions=n+len(excluded),excluded=excluded,rows=rows,report=report,
           complete=floor,possible=ceiling,
           scope="Retrospective joint analysis on four rival lengths. Expanded weight boxes, padded targets. "
                 "Preserve the earlier comparator quarantine. No exchange of inferred weights across bands.")


if __name__ == "__main__":
    run(options(__doc__).write)

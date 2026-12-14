"""Compare all five instruments under the same absolute error and sign decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh measure230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention
"""

from fractions import Fraction as Q
import json
import subprocess

from flint import ctx
from clocks230 import METHODS
from follow230 import STRESS
from grade229 import target
from grade230 import enclose,TICK
from peel227 import HERE,digest,encoded,lock,mode,need,save


def references(seed):
    even = json.loads(lock("grade230.json"))
    need(even["scale"]==TICK,"Even scale")
    positive = [row["bounds"] for row in even["rows"]]
    negative = [[d,b,a] for d,a,b in positive]
    ctx.prec,ctx.threads = 192,1
    fresh = [[enclose(v) for v in target(seed,j)] for j in range(48)]
    return {"primary":positive,"conjugate":negative,"fresh":fresh}


def gap(value,pair):
    x = Q(value)*TICK
    need(x.denominator==1 and pair[0]<=pair[1],"Resolution")
    return max(abs(int(x)-v) for v in pair)


def evaluate(reads,refs,budget):
    out = {}
    for key in METHODS:
        cap = budget["designs"][key]["ceiling"]
        out[key] = {}
        for arm in STRESS:
            entries = []
            for i,(row,r) in enumerate(zip(reads,refs,strict=True)):
                for j,(v,p) in enumerate(zip(row["pred"][key][arm],r,strict=True)):
                    entries.append([gap(v,p),i,j])
            out[key][arm] = dict(count=len(entries),peak=max(entries),
                       above_03=[x for x in entries if x[0]>3*TICK//100],
                       above_bound=[x for x in entries if x[0]>cap[x[2]]])
    flags = dict(correct=0,wrong=[],open=[],missed_large=[])
    for i,(row,(d,a,b)) in enumerate(zip(reads,refs,strict=True)):
        sign = row["pred"]["choice"]
        diff = (row["logs"][-1]-row["logs"][-2])*(1 if budget["sign"]["positive"] else -1)
        need(sign==((1 if diff>0 else -1) if abs(diff)>budget["sign"]["error"]*100 else 0),
             "Inconsistent abstention")
        sep = [a[0]-b[1],a[1]-b[0]]
        if not sign:
            flags["open"].append(i)
            if max(sep[0],-sep[1])>96*TICK//1000:
                flags["missed_large"].append(i)
        elif min(sign*x for x in sep)>0:
            flags["correct"]+=1
        else:
            flags["wrong"].append(i)
    out["sign"] = flags
    return out


def run(write):
    files = ("follow230.json","grade230.json","clocks230.json","follow230.py","clocks230.py",
             "grade230.py","grade229.py","peel227.py","FOLLOW_PLAN230.md")
    src = {f:digest(lock(f)) for f in files}
    src["measure230.py"] = digest((HERE/"measure230.py").read_bytes())
    d = json.loads(lock("follow230.json"))
    if write:
        seed = subprocess.check_output(["git","log","-1","--format=%H","--diff-filter=A",
                                        "--","FOLLOW_PLAN230.md"],cwd=HERE,text=True).strip()
        need(d["seed"]==seed,"Wrong panel seed")
    budget = json.loads(lock("clocks230.json"))
    ref = references(d["seed"])
    panels = {"primary":[a for a,b in d["pairs"]],"conjugate":[b for a,b in d["pairs"]],
              "fresh":d["fresh"]}
    results = {}
    for name,p in panels.items():
        row = evaluate(p,ref[name],budget)
        print(name,row["sign"])
        for k in METHODS:
            print(k,[(row[k][a]["peak"][0]/TICK,len(row[k][a]["above_bound"]),
                      len(row[k][a]["above_03"])) for a in STRESS])
        results[name] = row
    data = encoded(dict(inputs=src,scale=TICK,reference=ref,panels=results))
    save("measure230.json",data,write)


if __name__=="__main__":
    run(mode())

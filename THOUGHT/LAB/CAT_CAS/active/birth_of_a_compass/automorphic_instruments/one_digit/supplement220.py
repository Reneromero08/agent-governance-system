"""Check the profile and disclosure comparisons with the pinned Lean kernel through FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh supplement220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
import re
import subprocess

from band220 import check, committed, finish, options, pins, require
from cover210 import proof as arithmetic
from order212 import engine
from profile_compare220 import merged
from rescue_score220 import RECORDS, SRC as BASE
from shift212 import P
from stress_score220 import SRC as STRESS
from verify188 import find_lean_binary
from verify214 import threshold
from verify218 import reciprocal
from verify_shift212 import relative, T

DATA = (*RECORDS,"rescue","stress","geometry","paired","evaluation","proofs","cross")
SRC = ("supplement220.py","verify218.py","verify214.py","cover210.py","prove210.py","verify188.py",
       "geometry220.py","rescue_score220.py","stress_score220.py","order212.py",*BASE,*STRESS,
       *(k+".json" for k in DATA))


def compare(data):
    dense,sparse = merged(data)
    ref = {f["index"]:f["ratios"] for f in data["direct"]["forms"]}
    zeros = {f["index"]:f["searches"] for f in data["direct"]["forms"]}
    targets,misses,counts = [],[],Counter()
    i = None
    def test(k,x,y,strict=False):
        clause,ok = threshold(x,y,strict)
        targets.append(clause)
        counts[k]+=1
        if not ok:
            misses.append([i,k])
        return ok
    report = data["rescue"]
    checked = dict(predictions=dense,waves=data["waves"],matches=data["profile_matches"])
    links = reciprocal(checked,test)
    for i,(row,weight,f,wave,z) in enumerate(zip(report["rows"],data["weights"]["rows"],sparse,
                  dense["rows"]["fixed"],data["profile_fourths"]["rows"]["fixed"],strict=True)):
        idx = row["index"]
        require(idx==weight["index"] and f["packet"]==row["packet"]==i and
                row["abstained"]==f["abstained"]==wave["abstained"],"Reordered forecast")
        if row["abstained"]:
            continue
        require(len(z["roots"])==4 and z["roots"][:3]==wave["triple"]["roots"],"Changed triple")
        results = [test("fourth",abs(Q(str(z["roots"][3]))-Q(v["zeros"][3])),Q(1,1000))
                   for v in zeros[idx]]
        require(row["nodes"]==(all(results) and row["match"] and row["count"]),"Node count")
        for k,vals in weight["values"].items():
            err = max(abs(Q(f["fit"]["weights"][P.index(int(k))])-Q(v)) for v in vals)
            ok = test("tail" if int(k)<=157 else "boundary",err,Q(3,100))
            require(ok==(int(k) not in row["weight"]["missed"]),"Wrong weight grade")
        for group,values,tol in (("dense",wave["ratios"],T),("quarter",f["forecasts"]["primary"],Q(1,4000000))):
            e = max(relative(x,y) for mesh in ref[idx] for x,y in zip(values,mesh,strict=True))
            outcome = test(group,e,tol**2,True)
            require(outcome==(row["dense"] if group=="dense" else row["weight"]["quarter"]),"Wave grade")
    for loc in report["locations"]:
        i = loc["packet"]
        for arm,v in loc["arms"].items():
            if v["accepted"]:
                require(test(arm,Q(v["error"]),Q(1,100))==v["located"],"Location test")
    for r in report["cells"]:
        i = r["packet"]
        c = r["arms"]
        require(test("improved",Q(c["refit"]["maximum"]),Q(c["clip"]["maximum"]),True)==r["improved"],
                "Improvement test")
    for t in data["geometry"]["rows"]:
        i = t["packet"]
        for a in t["curvature"]:
            if a>0:
                test("positive",Q(0),Q(a),True)
    return targets,misses,dict(counts),links


def run(write):
    committed(*DATA)
    src = pins(*SRC)
    before = engine()
    ver = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in ver,"Unexpected Lean version")
    data = {k:check(k+".json") for k in DATA}
    require(all(data[k]["engine"]==before for k in ("paired","evaluation","proofs")),"Different FormalGen")
    seq,failed,counts,links = compare(data)
    counts["stress"] = len(data["stress"]["clauses"])
    seq.extend(data["stress"]["clauses"])
    require(all(re.fullmatch(r"\(\(\d+ : Nat\) \* \d+ (?:<|\u2264) \d+ \* \d+\)",v) for v in seq),
            "Expected a nonnegative integer comparison")
    print("Clauses",counts,len(seq),links,flush=True)
    tests = []
    for j in range(0,len(seq),960):
        tests.append(arithmetic({"point"+str(k):seq[k:k+48] for k in range(j,min(j+960,len(seq)),48)}))
    require(sum(sum(v["counts"].values()) for v in tests)==len(seq) and before==engine(),"Proof inventory")
    finish("supplement.json",src,write,counts=counts,exceptions=failed,arithmetic=tests,
           engine=before,version=ver,links=links,scope="Lean verifies the supplied cross products. "
           "Python computes the numerical references, extrema, combinatorics and interval enclosures.")


if __name__=="__main__":
    run(options(__doc__).write)

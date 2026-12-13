"""Audit primary and supplemental comparisons including every receipt for the two shared readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh confirm222.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import re
import subprocess

from band222 import prior, require, route, options
from cover210 import proof as arithmetic
from order212 import engine
from primary222 import RECORDS, SRC as BASE
from verify188 import find_lean_binary
from verify214 import threshold
from verify_shift212 import relative

DATA = (*RECORDS,"primary","stress","geometry","paired","evaluation","proofs","cross","shared_score","original",
        "single","pooled","observer","adaptive","cutoff","window","digits")
SRC = ("confirm222.py","supplement220.py","disclose222.py","verify218.py","verify214.py","cover210.py",
       "prove210.py","verify188.py","geometry220.py","stress_score220.py","order212.py","observer222.py",
       *BASE,*(k+".json" for k in DATA))


def run(write):
    import supplement220
    prior.committed(*DATA)
    src = prior.pins(*SRC)
    before = engine()
    ver = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in ver,"Lean version")
    data = {k:prior.check(k+".json") for k in DATA}
    require(all(data[k]["engine"]==before for k in ("paired","evaluation","proofs","window")),"Engine drift")
    # Reuse the profile comparison. The old study included a further refit
    # which this registration excludes. Check this panel's clips below.
    old = dict(data["primary"],cells=[])
    seq,failed,counts,links = supplement220.compare(dict(data,rescue=old))
    def test(i,k,a,b,ok,strict=False):
        line,actual = threshold(a,b,strict)
        require(actual==ok,"Unexpected "+k)
        seq.append(line)
        counts[k] = counts.get(k,0)+1
        if not ok:
            failed.append([i,k])
    refs = {f["index"]:f["ratios"] for f in data["direct"]["forms"]}
    for r,v in zip(data["primary"]["cells"],data["clip"]["rows"],strict=True):
        i = r["packet"]
        require(i==v["packet"],"Clip inventory")
        wave = v["clip"]["forecasts"]["primary"]
        idx = data["primary"]["rows"][i]["index"]
        err = max(relative(x,y) for mesh in refs[idx] for x,y in zip(wave,mesh,strict=True))
        test(i,"clip",err,Q(1,4000000)**2,r["clip"]["quarter"],True)
    for i,(a,c,v) in enumerate(zip(data["adaptive"]["rows"],data["cutoff"]["rows"],
                                     data["observer"]["rows"],strict=True)):
        require(a["packet"]==c["packet"]==v["packet"]==i,"Cutoff inventory")
        for k,b in a["arms"].items():
            if b["emit"]:
                out = v["arms"][k]
                lo,hi = map(Q,b["interval"])
                test(i,k+"Width",hi-lo,Q(6,100),True)
                test(i,k+"Rival",Q(b["cutoff"]),Q(c["rival"]),True)
                test(i,k+"Accuracy",Q(out["error"]),Q(3,100),out["accurate"])
                if c["in_box"]:
                    test(i,k+"Inclusion",Q(c["start"]),Q(b["cutoff"]),out["joint"],True)
    for k in ("stress","original","shared_score"):
        counts[k] = len(data[k]["clauses"])
        seq.extend(data[k]["clauses"])
    require(sum(counts.values())==len(seq) and
            all(re.fullmatch(r"\(\(\d+ : Nat\) \* \d+ (?:<|\u2264) \d+ \* \d+\)",v) for v in seq),
            "Comparison format or count")
    print("Submitted",counts,len(seq),links,flush=True)
    tests = []
    for j in range(0,len(seq),960):
        tests.append(arithmetic({"point"+str(k):seq[k:k+48] for k in range(j,min(j+960,len(seq)),48)}))
    require(sum(sum(v["counts"].values()) for v in tests)==len(seq) and before==engine(),"Proof inventory")
    prior.finish("confirmation.json",src,write,counts=counts,exceptions=failed,arithmetic=tests,
                 engine=before,version=ver,links=links,scope="Lean checks supplied integer products. Python "
                 "computes the numerical values, extrema, coverage, clipping and combinatorics.")


if __name__=="__main__":
    with route():
        run(options(__doc__).write)

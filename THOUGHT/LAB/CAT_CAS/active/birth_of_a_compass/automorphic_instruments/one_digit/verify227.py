"""Test the correction decision and certify the reduced comparisons with FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
import json
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE, check, finish, options, pins, require
from order212 import engine
from theory194 import proof
from verify188 import find_lean_binary
from verify214 import threshold
from peel227 import P, LABELS, PACKETS, DESIGN

CODE = ("verify227.py","PeelLaw.lean","compare227.py","wave227.py","reflect227.py","audit227.py",
        "mellin227.py","cover210.py","prove210.py","order212.py","theory194.py","verify188.py",
        "verify214.py","spectra227.json","../inputs.json","brackets224.json")
DATA = ("peel227.json","references227.json","compare227.json","audit227.json","mellin227.json")


def assess(pred,budget,label):
    # This part sees no answers. Include allowance for the numerical prediction.
    width = "20" if label=="prefix" else "80"
    case = "noisy" if label in ("plus","minus") else "clean"
    b = budget["budgets"][width][case]
    for name in PACKETS:
        for j,p in enumerate(P):
            raw,full = [Q(pred["rows"][name][label][k][j]) for k in ("raw","full")]
            radius = Q(b["full"][j]+budget["allowance"],10**12)
            yield name,p,j,raw,full,radius,abs(full-raw)>2*radius


def run(args):
    out = "verify227.json"
    require(not args.write or not (HERE/out).exists(),"Existing verification")
    before = engine()
    src = pins(*CODE,*DATA,*DESIGN,*PACKETS)
    pred,truth,results,budgets,mellin = [json.loads((HERE/k).read_bytes()) for k in DATA]
    for d in (results,budgets,mellin):
        require(all(src[k]==v for k,v in d["inputs"].items()),"Source mismatch")
    require(all(src[k]==v for k,v in pred["sources"].items()),"Forecast sources")
    require(list(P)==pred["primes"]==budgets["primes"],"Order")
    require(budgets["allowance"]==100 and budgets["unit"]=="1e-12","Precision")
    bracket = check("brackets224.json")
    require(bracket["engine"]==before,"Earlier certificate used a different engine")
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lab pin")
    laws = proof("PeelLaw",("diff","split","liftDifference","degree","gate"))
    claims = []
    def claim(a,b,strict=False):
        term,ok = threshold(Q(a),Q(b),strict)
        require(ok,"Inequality failed")
        claims.append(term)
    guard = {}
    lower,upper = [],[]
    for label in LABELS:
        strong = []
        caught = Counter()
        for name,p,j,raw,full,r,yes in assess(pred,budgets,label):
            data = truth["rows"][name]
            fine,ref = (Q(data[k][j]) for k in ("fine","release"))
            unit = Q(1,2000000)
            require(abs(fine-ref)<=unit and abs(full-fine)<=r,"Budget failure")
            if yes:
                claim(2*r,abs(full-raw),True)
                require(abs(full-fine)<abs(raw-fine),"Wrong direction")
                caught[p] += 1
                strong.append([name,p])
            if label=="clean":
                claim(abs(full-ref)+unit,Q(3,100))
                if p==127:
                    lo,hi = abs(raw-ref)-unit,abs(full-ref)+unit
                    claim(hi,lo,True)
                    lower.append(lo)
                    upper.append(hi)
        guard[label] = dict(fired=strong,counts=dict(caught))
    claim(314*max(upper),max(lower),True)
    limit = Q(15922,10**6)
    b = budgets["budgets"]["80"]["noisy"]["full"]
    for v in b:
        claim(Q(v+budgets["allowance"],10**12),limit,True)
    claim(limit,Q(128,100)*Q(bracket["lower"]),True)
    claims.sort()
    cert = arithmetic({"peel"+str(j):claims[j:j+20] for j in range(0,len(claims),20)})
    require(sum(cert["counts"].values())==len(claims) and before==engine(),"Proof drift")
    print(laws["status"],len(claims),{k:v["counts"] for k,v in guard.items()})
    finish(out,src,args.write,engine=before,version=version,algebra=laws,arithmetic=cert,gate=guard,
           min_ratio=str(max(lower)/max(upper)),worst_case=str(limit),
           scope="Exact finite difference, degree, interval gate, and final scalar inequalities. "
                 "No proof of the analytic argument, numerical enclosures, input tables, "
                 "or existence of eigenstates. The gate was designed after grading.")


if __name__=="__main__":
    run(options(__doc__))

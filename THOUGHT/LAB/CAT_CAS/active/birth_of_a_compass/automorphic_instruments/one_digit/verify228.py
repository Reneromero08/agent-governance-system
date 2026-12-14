"""Use FormalGen to audit the decision laws and exact comparisons behind the joint test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import json
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE, options, finish, pins, require
from order212 import engine
from theory194 import proof
from verify188 import find_lean_binary
from verify214 import threshold
from joint228 import P, PACKETS, FILES

SRC = ("verify228.py","tail228.py","controls228.py","drift228.py","JointLaw.lean","PeelLaw.lean","bound228.py","score228.py",
       "audit228.py","crossover228.py","bias228.py","wave228.py","reflect227.py",
       "wave227.py","collocate228.py","hecke228.py","seeds228.json","BIAS_PLAN228.md",
       "audit227.py","references227.json","../inputs.json","order212.py","cover210.py",
       "theory194.py","verify188.py","prove210.py","verify214.py",
       *("center228_"+str(j)+".txt" for j in range(5)),
       *("wave227_"+str(j)+".txt" for j in range(7)),*PACKETS,*FILES)
DATA = ("joint228.json","bias228.json","bound228.json","hecke228.json","score228.json",
        "audit228.json","crossover228.json","tail228.json","controls228.json","drift228.json",
        "public228.json")


def run(args):
    out = "verify228.json"
    require(not args.write or not (HERE/out).exists(),"Existing certificate")
    src = pins(*SRC,*DATA)
    before = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Kernel pin")
    joint = proof("JointLaw",("row","update","midpoint","peak","carry"))
    power = proof("PeelLaw",("diff","split","liftDifference","degree","gate"))
    items = [json.loads((HERE/f).read_bytes()) for f in DATA]
    pred,extra,bound,hecke,score,impl,flip,tail,controls,drift,pub = items
    for d in items[:-1]:
        require(all(src[f]==h for f,h in d.get("inputs",d.get("sources")).items()),"Stale input")
    checks = []
    def claim(a,b,strict=False):
        part,ok = threshold(Q(a),Q(b),strict)
        require(ok,"Failed reduced comparison")
        checks.append(part)
    cert = bound["certificate"]
    require(cert["coordinates"][:38]==pred["primes"]==hecke["primes"]==list(P),"Order")
    allowance = Q(1,10**10)
    for x in impl["limits"].values():
        claim(Q(x,10**15),allowance,True)
    for x in cert["steps"][-1][:38]:
        claim(Q(x,10**12)+allowance,Q(26195,10**6),True)
    claim(Q(26195,10**6),Q(3,100),True)
    claim(16*1978,31678)
    require(tail["primes"]==list(P) and tail["unit"]=="1e-12","Aliased coordinates")
    for case,limit,ceiling in zip(tail["full"],(10000,13370),(22456,29986),strict=True):
        require(case["limit_ppb"]==limit and len(case["radii"])==len(P),"Tail limit")
        for x in case["radii"]:
            claim(Q(x,10**12)+allowance,Q(ceiling,10**6),True)
    bad = tail["witness"]
    require(bad["prime"]==149 and bad["limit_ppb"]==13450,"Counterexample")
    claim(bad["bias_per_1e10"],bad["limit_ppb"]*10,True)
    claim(Q(3,100),Q(bad["lower"],10**12),True)
    lo,hi = [],[]
    for idx,name in enumerate(PACKETS):
        case = pred["rows"][name]
        ref = hecke["rows"][idx]
        delta = Q(ref["radius"],hecke["scale"])
        claim(delta,Q(1,10**10),True)
        for j,k in enumerate(ref["values"]):
            value = Q(k,hecke["scale"])
            for arm in ("short","plus","minus"):
                claim(abs(Q(case[arm]["joint"][j])-value)+delta,Q(3,100))
            lo.append(max(0,abs(Q(case["full"]["peel"][j])-value)-delta))
            hi.append(abs(Q(case["full"]["single"][j])-value)+delta)
    claim(max(hi),Q(34,10**9),True)
    claim(4783*max(hi),max(lo),True)
    for group in flip["groups"].values():
        claim(0,group["margin_units_1e12"],True)
        for row in group["by_id"].values():
            claim(100000,row["lower"],True)
            claim(row["upper"],100000000,True)
    checks.sort()
    receipt = arithmetic({"joint"+str(j):checks[j:j+22] for j in range(0,len(checks),22)})
    require(sum(receipt["counts"].values())==len(checks) and engine()==before,"Proof drift")
    print(joint["status"],power["status"],len(checks),"comparisons")
    finish(out,src,args.write,engine=before,version=version,joint=joint,local=power,arithmetic=receipt,
           scope="Ordered-ring decision and propagation rules, reciprocal power differences and "
                 "a binomial valuation step and integer comparisons. Conditional spectral enclosures, analytic reductions and "
                 "the correctness of the numerical libraries and their inputs are outside Lean.")


if __name__=="__main__":
    run(options(__doc__))

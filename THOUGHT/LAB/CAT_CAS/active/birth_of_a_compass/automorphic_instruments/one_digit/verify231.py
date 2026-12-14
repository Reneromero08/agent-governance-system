"""Pin the causal order of the evidence, audit the integer bounds and check the Lean algebra.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""


from fractions import Fraction as Q
import json
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE,options,finish,pins,require
from order212 import engine
from prove210 import le
from theory194 import proof
from verify188 import find_lean_binary

JOBS = ("drift","alias","panel","blind","grade","height","replay")
FILES = ("verify231.py","PositionLaw.lean","POSITION_PLAN231.md","peel227.py",
         "angular229.py","lattice229.py","budget229.py","grade229.py","clocks230.py","clocks230.json",
         "picard230.py","produce230.py","grade230.json","grade230.py","even230.py",
         "PICARD_PLAN230.md","picard230.json","predict230.json","predict230.py",
         "order212.py","prove210.py","cover210.py","theory194.py","verify188.py")
UNIT = 10**12
LIMIT = UNIT*3//100
RATES = dict(four=(250,100),neon=(40000,25000),compact=(1000000,300000),wide=(4000000,1000000))


def ceil(x):
    return -(-x.numerator//x.denominator)


def bound(table,kind,ppb):
    # Independent rational reconstruction of the rounded recurrence.
    x = Q(ppb,10**9)
    b = [a+c+ceil(x*l)+ceil(x*x*q) for a,c,l,q in zip(
        table["fundamentals"],table["floor"],table[kind],table["quadratic"],strict=True)]
    deriv = table["lipschitz"]
    require(len(b)==len(deriv)==table["k"] and all(min(row)>=0 for row in deriv),"Dimensions")
    y = [2*UNIT]*len(b)
    for _ in range(16):
        y = [min(4*UNIT,w+ceil(Q(sum(j*t for j,t in zip(row,y,strict=True)),UNIT)))
             for row,w in zip(deriv,b,strict=True)]
    return y[:3]


def inspect(tables,grade,check):
    require(len(tables)==7,"Missing schedule")
    for table in tables.values():
        require(table["base"]==bound(table,"common",0),"Exact-position bound")
        for kind in ("common","independent"):
            row = table["thresholds"][kind]
            p = row["ppb"]
            require(row["inside"]==bound(table,kind,p) and
                    row["next"]==bound(table,kind,p+1),"Clock radius")
            check(max(row["inside"]),LIMIT,False)
            check(LIMIT,max(row["next"]))
    totals = 0
    expected = {"four":(1,0,0),"neon":(85,13,12),"compact":(144,18,18),"wide":(144,18,18)}
    for design,(s,j) in RATES.items():
        cases = grade["results"][design]
        for i,label in enumerate(("fresh","primary","conjugate")):
            targets = 144 if i==0 else 18
            for key,ppb in (("clean",0),("common",s),("jitter",j),("contrast",1000000)):
                item = cases[label][key]
                totals += targets*item["n"]
                hits = expected[design][i] if key=="contrast" else targets
                require(item["hit"]==hits and item["miss"]==targets-hits and not item["open"]
                        and not item["above"],"Wrong decisions")
                cap = bound(tables[design],"independent" if key=="jitter" else "common",ppb)
                require(item["bounds"]==cap,"Budget")
                for w,c in zip(item["worst"],cap,strict=True):
                    check(w[0],c,False)
                top = max(item["worst"])[0]
                if hits==targets:
                    check(max(cap),LIMIT)
                else:
                    check(LIMIT,top)
    require(totals==23040,"Checks")


def walls(alias,height,check):
    require(alias["unit"]==UNIT and len(alias["collisions"])==4,"Comparisons")
    for v in alias["collisions"].values():
        check(2*LIMIT,v["b_gap"])
        require(len(v["errors"])==2 and all(len(r)==4 for r in v["errors"]),"Reports")
        for e in v["errors"]:
            check(max(e),UNIT//100000)
    check(2*LIMIT,alias["short"]["separation"])
    check(alias["short"]["relative"],UNIT//100000)
    v = height["values"]
    n = height["unit"]
    require(n==10**18 and (v["height_lower"],v["height_upper"],v["scale"])==(25885,25912,10**6),
            "Analytic levels")
    check(6*n//100,v["swap_gap"])
    check(v["swap_bound"],n//100000)
    check(v["max_phase_price"],5*n//10**11)
    check(v["noise"]*100,3*v["split_slope"])
    check((v["noise"]+v["residual"])*100,3*v["ramified_slope"])
    check(v["split_error"],3*n//100)
    check(v["ramified_error"],3*n//100)


def run(args):
    name = "verify231.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    src = pins(*FILES,*(x+"231."+s for x in JOBS for s in ("json","py")))
    data = [json.loads((HERE/(x+"231.json")).read_bytes()) for x in JOBS]
    for obj in [*data,json.loads((HERE/"grade230.json").read_bytes())]:
        require(all(src[k]==h for k,h in obj["inputs"].items()),"Changed source")
    cost,alias,panel,blind,grade,height,replay = data
    require(cost["units"]==blind["unit"]==grade["unit"]==UNIT and cost["parts"]==10**9,"Units")
    require(panel["seed"]=="e70fb2255cdc7bf06e2d9d2c0dc50b2171621f98","Registration")
    require(sum(row["total"] for row in replay["checks"].values())==23040,"Ball count")
    clauses = []
    def check(a,b,strict=True):
        require(0<=a and (a<b if strict else a<=b),"False comparison")
        clauses.append(le(Q(a),Q(b),strict))
    for v in replay["checks"].values():
        check(v["peak"],replay["scale"]//10**12)
    inspect(cost["tables"],grade,check)
    walls(alias,height,check)
    law = proof("PositionLaw",("swap","slope","parity","erase","contrast","quadratic","scale",
                               "separate","resolve","shared","jitter"))
    proof_record = arithmetic({"position"+str(i):clauses[i:i+18] for i in range(0,len(clauses),18)})
    require(sum(proof_record["counts"].values())==len(clauses) and engine()==start,"Drift")
    print(law["status"],len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=proof_record,
           scope="Ring algebra, conditional implications and comparisons of extracted endpoints. "
                 "Rational recurrence, data extraction, numerical solves and interval enclosures "
                 "are external. This does not mechanize calculus, infinite tails, unique "
                 "factorization, simultaneous approximation or the full existence argument.")


if __name__=="__main__":
    run(options(__doc__))

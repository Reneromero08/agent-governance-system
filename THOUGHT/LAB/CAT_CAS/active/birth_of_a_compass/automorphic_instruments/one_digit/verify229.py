"""Bind the four-query theorem, geometric gates, infinite tail envelope and lattice tests to FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

from fractions import Fraction as Q
import json
import subprocess

from cover210 import proof as arithmetic
from digitbase import HERE,options,finish,pins,require
from order212 import engine
from theory194 import proof
from verify188 import find_lean_binary
from verify214 import threshold

DATA = ("readings","forecast","budget","grade","fault","symmetric","identify")
SRC = ("verify229.py","ReturnLaw.lean","JointLaw.lean","SplitLaw.lean","split228.py",
       "order212.py","cover210.py","theory194.py","verify188.py","verify214.py","prove210.py",
       "ANGULAR_PLAN229.md","angular229.py","lattice229.py","budget229.py","grade229.py",
       "fault229.py","symmetric229.py","identify229.py","peel227.py")
D = 10**18
U = 10**12


def outward(row):
    # Rebuild all updates in integer arithmetic, rounding each step upwards.
    size = row["k"]
    x = [2*U]*size
    E = row["lipschitz"]
    require(len(E)==size and all(len(r)==size and min(r)>=0 for r in E),"Dimension")
    b = [sum(row[k][i] for k in ("noise","fundamentals","powers_and_far")) for i in range(size)]
    for actual in row["history"]:
        x = [min(4*U,b[i]+(sum(a*y for a,y in zip(e,x,strict=True))+U-1)//U)
             for i,e in enumerate(E)]
        require(all(f>=v for f,v in zip(x,actual,strict=True)),"Rounding")
    require(len(row["history"])==16,"Iteration count")
    return x[:3]


def run(args):
    dst = "verify229.json"
    require(not args.write or not (HERE/dst).exists(),"Already sealed")
    files = [s+"229.json" for s in DATA]
    src = pins(*SRC,*files)
    initial = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    objs = [json.loads((HERE/f).read_bytes()) for f in files]
    for obj in objs:
        require(all(src[f]==h for f,h in obj["inputs"].items()),"Stale input")
    packet,fore,budget,grade,bad,sym,identity = objs
    require(grade["unit"]=="1e-15" and grade["radius"]==1 and budget["unit"]=="1e-12"
            and all(o["unit"]=="1e-18" for o in (bad,sym,identity)),"Units")
    comparisons = []
    def lt(a,b):
        s,ok = threshold(Q(a),Q(b),True)
        require(ok,"False comparison")
        comparisons.append(s)
    law = proof("ReturnLaw",("box","den","factor","slope","nested","recenter",
                             "zeroReturn","eliminate"))
    pair = proof("SplitLaw",("swap","samples","inverse"))
    vector = proof("JointLaw",("row","update","midpoint","peak","carry"))
    # Margins in the scalar proof and the projection gate.
    lt(6561**2,25*1732104)
    lt(Q(50,99999)*Q(10,19),Q(264,10**6))
    b = Q(2,124)+Q(250,99999)
    lt(b*(Q(15625,11753)+Q(15625,10296))/2,Q(26519,10**6))
    opt = sym["optional"]
    lt(Q(9,10),Q(opt["c"][0],D))
    lt(0,D+opt["mid"][0])
    lt(opt["mid"][1]+D,opt["c"][0]+D)
    for v in opt["relative"]:
        lt(v[1],D//10**14)
    for v in sym["joint_upper"]:
        lt(Q(v,D),Q(2,1000))
    for w in bad["witnesses"].values():
        lt(Q(6,100),Q(w["target_gap_floor"],D))
        for _,hi in w["relative"]:
            lt(Q(hi,D),Q(1,10**5))
        lt(Q(21,10**6),Q(w["extra_floor"],D))
    for key,name in (("first_two","early"),("2","two"),("3","three")):
        item = identity["design"][key]
        item = item.get("best",item)
        grid = identity["grid"][name]
        require(item["returns"]==grid["returns"],"Probe schedule")
        lt(Q(6,1000)+Q(2,99999),Q(item["floor"],D))
        lt(Q(item["threshold"],D),Q(grid["minimum_per_1000"],1000))
    lt(Q(identity["silent_upper"],D),Q(1,10**5))
    outward_rows = {name:outward(row) for name,row in budget["cases"].items()}
    for k,m in (("half",100),("return",21),("eight",280)):
        for x in outward_rows[k]:
            lt(Q(x,U)+Q(1,10**10),Q(m,10**4))
    require(len(fore["rows"])==len(grade["centers"])==len(packet["rows"])==48,"Panel size")
    lt(Q(grade["drift"],10**15),Q(1,10**10))
    for arm in ("return","eight","eight_plus","eight_minus"):
        misses = []
        for j,(row,t) in enumerate(zip(fore["rows"],grade["centers"],strict=True)):
            require(len(row[arm])==len(t)==3,"Prediction count")
            for i,(v,a) in enumerate(zip(row[arm],t,strict=True)):
                gap = abs(Q(v)-Q(a,10**15))
                if arm=="return" and gap>Q(3,100):
                    lt(Q(3,100)+Q(1,10**15),gap)
                    misses.append([j,i])
                else:
                    lt(gap+Q(1,10**15),Q(3,100))
        require(misses==[x[1:] for x in grade["results"][arm]["misses"]],"Wrong failures")
    require(len(grade["results"]["return"]["misses"])==90,"Changed control")
    receipt = arithmetic({"angular"+str(j):comparisons[j:j+20] for j in range(0,len(comparisons),20)})
    require(sum(receipt["counts"].values())==len(comparisons) and initial==engine(),"Drift")
    print(law["status"],len(comparisons),"comparisons",outward_rows)
    finish(dst,src,args.write,engine=initial,version=version,law=law,pair=pair,vector=vector,
           arithmetic=receipt,outward_units_1e12=outward_rows,
           scope="Ordered-ring identities, slope numerator bound, nested error, update laws "
                 "and integer comparisons. Analytic implications, interval calculations, "
                 "raw input integrity beyond the pinned files and software correctness are external.")


if __name__=="__main__":
    run(options(__doc__))

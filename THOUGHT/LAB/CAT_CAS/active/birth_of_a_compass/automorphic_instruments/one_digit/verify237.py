"""Run the Lean kernel via FormalGen and verify the measured numerical premises.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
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

from math import comb,prod
from grade237 import REG

JOBS = ("register","read","tag","grade","rate","helly","count","wave")
FILES = ("verify237.py","Future.lean","rank237.py","freeze237.py","test_237.py",
         "stream237.py","stream237.json","order212.py","cover210.py","prove210.py",
         "theory194.py","verify188.py","witness236.json","digitbase.py")
LAWS = tuple(["recover","continuation","noDecoder","endpoints","uncross","extremal","outward","tag","cycle","impossible","pairs"])
T = 10**12


def verify(data,check):
    reg,b,t,g,r,h,c,w = data
    require(REG==pins("register237.json")["register237.json"],"Seed")
    ds = [json.loads((HERE/"bound236.json").read_bytes())["options"][k] for k in (1,7)]
    p,q = [d["c"] for d in ds]
    L,U = c["limits"]
    require(p<0<q and (L,U)==(2*T,66*T),"Box")
    check(L+U,4*(q-p))
    check(q*L-p*U,4*T*(q-p))
    for i,(d,z) in enumerate(zip(ds,(L,U))):
        e = d["cap"]
        m = 4*T+4*abs(d["c"])+e
        check(2*e,z)
        check(z+e,m)
        require(c["upper"][i]==comb(2*m+3,3)*(2*e+1)**3 and
                c["lower"][i]==comb(2*z-6*e+3,3)*(2*e+1)**3 and
                c["narrow"][i]*4==comb(2*e+3,3)*comb(2*e+4,3),"Size formula")
    for j,cap in zip(("lower","upper","narrow"),(490,499,444)):
        x = prod(c[j])+int(j=="upper")
        check(2**(cap-1),x)
        check(x,2**cap,False)
    for k,n in (("balanced",96),("faint",96),("picard",220)):
        a = g["memory"][k]
        s = a["stats"]
        require(s["rows"]==n==len(b["calls"][k]) and sum(a["cover"].values())==2*n
                and s["two_exact"]==0 and set(a["cover"])<={"3","4","5","6"},"Archive")
        check(s["one"],s["eight"],False)
        check(s["eight"],s["all"],False)
        check(s["two"],s["all"],k=="faint")
        check(s["all"],n,False)
    check(4*10**14,99999*4000040001,False)
    check(4*949000000,4000040001)
    require(w["counts"]==dict(unique=160,multiple=60,cycle=220) and w["twin"]==0,"Picard")
    check(4000040001*2,w["gap"])
    for k in ("replay","balanced","faint"):
        v = g["tags"][k]
        require(len(t["calls"][k])==v["n"]==v["tag_unique"]==v["tag_reject"]==96
                and v["old_wrong"]==v["tag_reject_wrong"]==v["tag_orient"],"Tag")
        check(v["three_position"],v["three_detect"],False)
        check(v["three_detect"],v["tag_unique"])
        check(v["three_wrong"],1,False)
    check(85,g["tags"]["replay"]["tag_reject_wrong"])
    require(h["hits"]==[["normal",12,False,[1,2,6]]] and h["trials"]==32256,"Search")
    row = h["proof"]["orientations"][1]["rows"][0]
    require(row["box"]==[[57832448918,79980232240],[-62928871692,63071128308]]
            and row["bands"]==[[u,l*T,v*T] for u,l,v in
              [(-864501850484,-58662522924,173969098104),
               (1100263886242,-218119712154,56562518074),
               (-17666335250709,-1386912214904,-1063060648366)]],
            "Future.impossible and Future.pairs")
    check(Q(1,1000),Q(h["proof"]["gap"]))
    for k,i,a,o in (("normal",75,11,10),("faint",74,13,12),("replay",38,14,11)):
        tab = r["rates"][k]["clean"]
        require(tab["changed"]==[[i,a,o]],"Threshold")
        for name,u in (("both",a),("online",o)):
            v = tab[name]
            require(v==[v[0]]*u+[v[0]+1]*(17-u),"Monotonicity")
            check(v[u-1],v[u])
        require(tab["exact"]==[v[-1]]*3,"Axis")


def run(args):
    name = "verify237.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    data = [json.loads((HERE/(k+"237.json")).read_bytes()) for k in JOBS]
    src = pins(*FILES,*(k+"237.json" for k in JOBS),
               *sorted({k for obj in data for k in obj["inputs"]}))
    for obj in data:
        require(all(src[k]==v for k,v in obj["inputs"].items()),"Pin")
    clauses = []
    def check(x,y,strict=True):
        require(0<=x and (x<y if strict else x<=y),("Comparison",x,y))
        clauses.append(le(Q(x),Q(y),strict))
    verify(data,check)
    law = proof("Future",LAWS)
    audit = arithmetic({"bound"+str(i):clauses[i:i+18] for i in range(0,len(clauses),18)})
    require(sum(audit["counts"].values())==len(clauses) and start==engine(),"FormalGen change")
    print(law["status"],len(LAWS),"laws",len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           scope="Conditional future sufficiency, scalar endpoint and tag rules, cyclic fault, "
                 "explicit planar contradiction, pair witnesses and arithmetic comparisons. "
                 "Finite search, counts, analytic bounds and interpretation are separate.")


if __name__=="__main__":
    run(options(__doc__))

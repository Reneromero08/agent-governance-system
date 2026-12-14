"""Audit the finite cover, orientation, signs and sealed scores with Lean via FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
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

JOBS = ("cover","certify","instrument","panel","blind","grade","refine","correlate","horizon")
FILES = ("verify233.py","CompassAnchor.lean","ANCHOR_PLAN233.md","peel227.py","height231.py",
         "panel231.py","angular229.py","lattice229.py","budget229.py","picard230.py","produce230.py",
         "bound232.py","search232.py","blind232.py","grade230.py","even230.py",
         "order212.py","prove210.py","cover210.py","theory194.py","verify188.py")
REG = "f3a9dc7957029ecc1bee4a9756bfea1f69ec8e52"
LAWS = tuple(["decision","noReader","centers","gain","evenProduct","oddContrast","signMargin","robust","transfer","drift","promise","certify","tie","four"])
U,T = 10**18,10**12


def angular(w,c,inst,h,check):
    require(c["unit"]==inst["unit"]==h["unit"]==U and inst["scale"]==T,"Rates")
    require(w["first"]==c["first"]==30001 and w["scale"]==c["scale"]==10**6,"Witness")
    require(c["triples"]==644956 and c["even"]==79079 and c["uncovered"]==0 and
            len(w["rows"])==sum(c["certificates"].values())==17030,"Census")
    check(c["triples"]*6,158*157*156,False)
    check(158*157*156,c["triples"]*6,False)
    check(c["even"]*6,79*78*77,False)
    check(79*78*77,c["even"]*6,False)
    check(c["triples"],c["even"]+sum(c["newly_covered"].values()),False)
    check(Q(6,100),Q(2*c["first"],c["scale"]))
    check(h["coefficients"]["price"],2*U)
    check(c["peak_offset"],U//50)
    check(U//10,h["slope"])
    check(U*996//10**8+c["tail"],c["log"],False)
    check(c["log"]*U,c["relative"]*(U-c["log"]),False)
    check(c["relative"],U//100000)
    a = inst["alice"]
    m,q = zip(*a["design"]["row"],strict=True)
    require({abs(i) for i in m}=={17,49,60,99},"A sites")
    require(all(sum(w for i,w in zip(m,q,strict=True) if i%2==j)==0 for j in (0,1)),"Balance")
    b = a["bounds"]
    require(b["height"]==50000 and b["readings"]==8 and b["history"][0]==2*U and
            len(b["history"])==13 and b["cap"]==99,"A filter")
    check(4*max(map(abs,m)),632)
    check(sum(map(abs,q))*U,b["norm"]*T,False)
    check(b["norm"],b["costs"][0]*99999,False)
    for i,j in zip(b["history"],b["history"][1:]):
        check(sum(b["costs"])*U+i*b["lip"],j*U,False)
    final = b["history"][-1]
    check(final,U*3//100)
    check(b["ram_base"]*U+b["loss"]*final,b["ram"]*b["ram_slope"],False)
    check(b["ram"],U*3//100)


def transfer(inst,p,b,h,check):
    require(p["seed"]==REG and p["ticks"]==10**14 and b["unit"]==T and
            len(p["fresh"])==48 and len(p["pairs"])==6,"Panel")
    require(len(p["alice"])==8 and len(p["bob"])==278 and
            not {abs(i) for t,i in p["alice"]}&{abs(i) for t,i in p["bob"]},"Views")
    require(h["scale"]==10**9 and len(h["rows"])==8,"Thresholds")
    check(h["pilot"]["radius"],562*U//1000)
    require([a["message"] for a in b["anchors"]]==[-1,1,0],"Anchor signs")
    for a in b["anchors"][:2]:
        _,x,y = a["alice"]
        check(6*(inst["alice"]["bounds"]["history"][-1]+10**6)*T,abs(x-y)*U)
        for v in a["trials"]:
            check(3*562*T//1000+1,abs(v["estimate"]))
    # Full lattice enclosure plus relative report perturbation.
    tail = Q(3,10**7)
    check((tail+Q(95,10**7))/(1-tail),Q(1,100000))
    for j,(r,hp) in enumerate(zip(inst["bob"],h["rows"],strict=True)):
        require(r["prime"]==hp["prime"] and r["height"]==hp["height"],"Band")
        d = r["bounds"]
        require(sum(d["costs"])==d["radius"] and all(x>=0 for x in d["costs"]),"Costs")
        check(sum(abs(k) for m,k in r["row"])*U,d["norm"]*T,False)
        check(d["norm"],d["costs"][0]*99999,False)
        check(d["pressure"],d["radius"])
        if j in (1,2,3,7):
            check(r["collision_price"],U//100000)
        for key,k in (("promise",1),("honest",2)):
            v = hp[key]
            require(v["upper"]==k*d["radius"],"Horizon")
            check(v["gap"],4*h["scale"],False)
            check(v["cost"],U//100000)
            check(v["gap"]*U,v["upper"]*h["scale"])
            if v["gap"]==4*h["scale"]:
                require(j==3 and k==2,"Saturated")
            else:
                check(v["upper"]*h["scale"]*100,v["gap"]*U*107)
        if j!=3:
            check(hp["promise"]["upper"]*h["scale"]*187,hp["honest"]["gap"]*U*100)


def scores(inst,g,ref,corr,check):
    for block in (g,ref,corr):
        require(block["unit"]==T,"Resolution")
        for name,group in block["results"].items():
            n = 48 if name=="fresh" else 6
            a = group["alice"]
            require(a["total"]==a["hit"]==3*n and a["over"]==a["miss"]==0,"Three targets")
            check(a["peak"],T*3//100)
            require(len(group["bob"])==8,"Filters")
            for j,r in enumerate(group["bob"]):
                for key,inv in (("clean","reverse"),("robust","stale")):
                    u,v = r[key],r[inv]
                    require(sum(u.values())==n and not u["wrong"] and not v["correct"] and
                            u["correct"]==v["wrong"] and u["open"]==v["open"] and
                            u["silent"]==v["silent"],"Wrong sign or control")
                    if name=="fresh" or block is not g:
                        require(not u["open"],"Open sign")
                if name=="fresh" or block is corr:
                    d = inst["bob"][j]["bounds"]
                    require(r["over"]==r["pressure_over"]==0,"Unresolved envelope")
                    check(r["peak"]*10**6+d["pressure"],d["radius"]+10**6,False)
    require(sum(z["clean"]["open"] for z in g["results"]["primary"]["bob"])==1,"Initial grade")
    require(sum(z["pressure_over"] for z in ref["results"]["primary"]["bob"])==1,"Second grade")
    for name,block,expected in (("fresh",g,(305,277)),("primary",corr,(39,36)),
                                ("conjugate",corr,(39,36))):
        vals = block["results"][name]["bob"]
        require(tuple(sum(r[k]["correct"] for r in vals) for k in ("clean","robust"))==expected,
                "Sign totals")


def run(args):
    name = "verify233.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    src = pins(*FILES,*(k+"233."+f for k in JOBS for f in ("json","py")))
    data = [json.loads((HERE/(k+"233.json")).read_bytes()) for k in JOBS]
    for obj in data:
        require(all(src[k]==v for k,v in obj["inputs"].items()),"Pin")
    w,c,inst,p,b,g,r,t,h = data
    clauses = []
    def check(x,y,strict=True):
        require(0<=x and (x<y if strict else x<=y),("Comparison",x,y))
        clauses.append(le(Q(x),Q(y),strict))
    angular(w,c,inst,h,check)
    transfer(inst,p,b,h,check)
    scores(inst,g,r,t,check)
    law = proof("CompassAnchor",LAWS)
    audit = arithmetic({"bound"+str(i):clauses[i:i+18] for i in range(0,len(clauses),18)})
    require(sum(audit["counts"].values())==len(clauses) and start==engine(),"FormalGen change")
    print(law["status"],len(LAWS),"laws",len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           scope="Decision tree, ordered algebra, Boolean transfer and extracted comparisons. "
                 "Coverage enumeration, analytic bounds, identification of the model, "
                 "ball calculations, witnesses and data extraction remain outside Lean.")


if __name__=="__main__":
    run(options(__doc__))

"""Audit registration, rational margins and proof dependencies for the finite angular study.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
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

JOBS = ("search","bound","panel","blind","grade","replay","match","sparse","apply")
FILES = ("verify232.py","AngularBand.lean","BAND_PLAN232.md","peel227.py","height231.py",
         "panel231.py","angular229.py","lattice229.py","budget229.py","picard230.py","produce230.py",
         "grade230.json","grade230.py","even230.py","PICARD_PLAN230.md","picard230.json",
         "predict230.json","predict230.py","order212.py","prove210.py","cover210.py",
         "theory194.py","verify188.py")
LAWS = tuple(["balanced","reflect","oddPower","centering","envelope","iterate","ordered","margin","oneBit","plateau"])
REG = "78592769890b8c29b9770b46692c285b5fff9f18"
U = 10**18
T = 10**12
LIMIT = 3*U//100
BANDS = [(18,30300,30800),(23,29000,29500),(28,28300,28500),(33,27700,27800),
         (38,27200,27300),(50,26930,26950),(55,26750,26800),(99,26445,26448),
         (343,26000,26000)]


def ceil(x):
    return -(-x.numerator//x.denominator)


def balanced(m,q):
    require(len(m)==len(q) and len(set(m))==len(m),"Index shape")
    for parity in (0,1):
        require(sum(w for i,w in zip(m,q,strict=True) if i%2==parity)==0,"Constant not canceled")


def bands(d,bd,r,check):
    require(len(d["rows"])==len(bd["rows"])==len(BANDS),"Bounds missing")
    for (M,t,w),a,p in zip(BANDS,d["rows"],bd["rows"],strict=True):
        lo,hi = p["lower"],p["upper"]
        L = 223 if M==343 else M-1
        require((a["cap"],a["height"],a["hidden"],a["through"])==(M,t,L,w)
                and (hi["cap"],hi["height"],lo["hidden"],lo["through"])==(M,t,L,w),"Range")
        m,q = zip(*a["row"],strict=True)
        balanced(m,q)
        require(max(map(abs,m))==M and len(set(map(abs,m)))*2-(0 in m)==hi["readings"],"Sites")
        check(t,w,False)
        check(6*U//100,lo["gap"])
        check(2*lo["cubic"],lo["floor"])
        check(lo["relative"],U//100000)
        check(sum(map(abs,q))*U,hi["norm"]*T,False)
        check(hi["norm"],hi["costs"][0]*99999,False)
        h = hi["history"]
        require(len(h)==13 and h[0]==2*U and len(hi["costs"])==6,"Initial")
        for x,y in zip(h,h[1:]):
            cost = sum(hi["costs"])*U+x*hi["lip"]
            require(y==ceil(Q(cost,U)),"Recurrence")
            check(cost,y*U,False)
        check(h[-1],LIMIT)
        check(hi["ram_base"]*U+hi["loss"]*h[-1],hi["ram"]*hi["ram_slope"],False)
        check(hi["ram"],LIMIT)
        profiles = r["results"][str(M)]["profiles"]
        require([x["height"] for x in profiles]==sorted({t,w}),"Endpoints")
        for v in profiles:
            check(v["before"],lo["relative"],False)
        if L==M-1:
            check(U//100000,profiles[0]["edge"])


def grades(g,r,match,bd,check):
    require(sum(h["checks"] for h in r["results"].values())==4320,"Replay")
    caps = {str(p["upper"]["cap"]):p["upper"] for p in bd["rows"]}
    for label,x in match["gaps"].items():
        require(x==min(max(a[0]-b[1],b[0]-a[1],0) for d,a,b in g["refs"][label]),"Gap")
        check(6*T//100,x)
    check(4*(Q(1,99999)+Q(3,10**7)),Q(42,10**6))
    for key in ("18","23","99","343"):
        require(r["results"][key]["checks"]==1080,"Missing checks")
        m = match["results"][key]
        for name,k in (("fresh",48),("single",6),("both",12)):
            z = m[name]
            require(z["winners"]==[j^int(name=="both") for j in range(k)] and
                    z["correct"]==(0 if name=="both" else k),"Gallery")
            check(42000,min(z["margins"]))
        for label,n in (("fresh",48),("primary",6),("conjugate",6)):
            row = g["results"][key][label]
            require(row["swap_gap"]==0,"Orientation")
            for kind in ("clean","calibrated","exchanged","reversed"):
                v = row[kind]
                expected = [n,0,0] if kind=="reversed" else [n,n,n]
                require(v["hits"]==expected and v["total"]==sum(expected)
                        and not v["open"] and not v["above"],"Grade")
                if kind!="reversed":
                    for j,(peak,_,_) in enumerate(v["peak"]):
                        b = caps[key]["ram"] if j==0 else caps[key]["history"][-1]
                        check(peak*10**6,b+10**6,False)


def sparse(s,a,check):
    require(s["tick"]==T and s["unit"]==U and len(a["cases"])==10,"Grid")
    found = {}
    count = 0
    for k,group in s["results"].items():
        require(len(group)==9,"Grid size")
        for t,cell in group.items():
            passed = []
            for trial in cell["trials"]:
                count += 1
                m = trial["m"]
                i,j = trial["pair"]
                require(len(m)==int(k) and m[i]%2==0 and m[j]%2==1,"Sparse parity")
                for q in trial["rows"]:
                    balanced(m,q)
                y = 2*U
                for _ in range(12):
                    y = min(4*U,trial["base"]+ceil(Q(trial["lip"]*y,U)))
                total = max(y,ceil(Q(trial["cost"]*U,trial["slope"])))
                require(y==trial["split"] and total==trial["error"] and
                        trial["passed"]==(total<LIMIT),"Sparse recurrence")
                if total<LIMIT:
                    check(total,LIMIT)
                    passed.append((max(map(abs,m))*4,m,total))
                else:
                    check(LIMIT,total,False)
            require(min((v[0] for v in passed),default=None)==cell["ceiling"],"Sparse maximum")
            if passed:
                found[int(k),int(t)] = min(passed,key=lambda v:v[0])
    require(len(found)==10 and count==65,"Candidate count")
    for case in a["cases"]:
        best,m,total = found.pop((case["count"],case["t"]))
        require(case["sites"]==[4*i for i in m] and max(map(abs,case["sites"]))==best,"Selected rule")
        for label,n in (("fresh",144),("primary",18),("conjugate",18)):
            v = case["scores"][label]
            require(v["hits"]==n and not any(v[x] for x in ("open","misses","over")),"Retrospective")
            check(max(v["peak"])[0]*10**6,total+10**6,False)
    require(not found,"Coverage")


def run(args):
    name = "verify232.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    src = pins(*FILES,*(x+"232."+f for x in JOBS for f in ("json","py")))
    data = [json.loads((HERE/(x+"232.json")).read_bytes()) for x in JOBS]
    for obj in [*data,json.loads((HERE/"grade230.json").read_bytes())]:
        require(all(src[k]==h for k,h in obj["inputs"].items()),"Pin")
    d,bd,p,b,g,r,m,s,a = data
    require(p["seed"]==REG and p["ticks"]==10**14 and d["scale"]==b["unit"]==g["unit"]==a["unit"]==T
            and bd["unit"]==r["unit"]==U and m["gap_unit"]==T and m["margin_unit"]==10**9,"Units")
    clauses = []
    def check(x,y,strict=True):
        require(0<=x and (x<y if strict else x<=y),"Comparison")
        clauses.append(le(Q(x),Q(y),strict))
    bands(d,bd,r,check)
    grades(g,r,m,bd,check)
    sparse(s,a,check)
    law = proof("AngularBand",LAWS)
    audit = arithmetic({"bound"+str(i):clauses[i:i+18] for i in range(0,len(clauses),18)})
    require(sum(audit["counts"].values())==len(clauses) and start==engine(),"FormalGen change")
    print(law["status"],len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           scope="Conditional algebra and extracted integer comparisons. Analytic inequalities, "
                 "the product model, numerical enclosures, source extraction, LP and search "
                 "are external to the Lean kernel.")


if __name__=="__main__":
    run(options(__doc__))

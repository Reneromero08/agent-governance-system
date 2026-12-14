"""Verify the local laws and arithmetic via the live Lean kernel in FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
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

JOBS = ("bound","panel","blind","grade","edge","retry","median")
FILES = ("verify234.py","AnonymousFrame.lean","UNLABELED_PLAN234.md","instrument233.py",
         "instrument233.json","panel233.py","panel233.json","grade233.py","grade233.json",
         "correlate233.json","blind233.py","blind233.json","peel227.py","height231.py",
         "panel231.py","angular229.py","lattice229.py","budget229.py","picard230.py","produce230.py",
         "bound232.py","search232.py","blind232.py","grade230.py","order212.py","prove210.py",
         "cover210.py","theory194.py","verify188.py")
REG = "b800b5416bac52c446eeb7a6186c66758c05b698"
LAWS = tuple(["uncross","midpoint","reflect","indexed","fallback","promise","twoFits","isolated","retry","cube","coordinate","conflict","path","oddCycle","lower"])
T,U = 10**12,10**18


def budget(d,norm,cap,check):
    require(d["radius"]==sum(d["costs"]) and all(i>=0 for i in d["costs"]),"Budget")
    check(norm*10**6,d["norm"],False)
    check(d["norm"],d["costs"][0]*99999,False)
    check(d["pressure"],d["costs"][0])
    check(d["radius"]+2*10**6,cap*10**6)


def instruments(d,e,r,check):
    require(d["unit"]==10**6 and e["unit"]==U and r["unit"]==T,"Units")
    for name,v in d["designs"].items():
        a,b = v["readers"]
        require(a["m"]!=b["m"],"Overlapping angles")
        for z in (a,b):
            budget(z["budget"],abs(z["q"]),z["ceiling"]*10**6,check)
        x,y = a["ceiling"],b["ceiling"]
        require(v["cost"]==2*(x+y)+y and (v["promise"],v["through"])==
                ((125000,32) if name=="low" else (80000,50)),"Promise")
        check(2*x+y,v["promise"])
        check(v["cost"],v["promise"])
        check(v["through"]*v["promise"],4000000,False)
        check(4000000,(v["through"]+1)*v["promise"])
    r0 = Q(1,125)
    lip = r0/(1-r0)**2
    def price(l,z):
        check(l,1)
        check(l*U,z*(1-l),False)
        check(z,U//100000)
    c,w = e["cycle"],e["near"]
    require((c["size"],c["step"],c["margin"],c["unit"])==(801,2,400,1000),"Cycle")
    price(lip*Q(c["step"],2*c["unit"]),c["cost"])
    check(125,c["margin"])
    check(c["margin"]*4,4000)
    require(w["scale"]==T and w["sites"]==286 and w["free_step"]==-10**9,"Near twins")
    price(Q(3,10**7)+lip*Q(abs(w["free_step"]),T),w["free_price"])
    L = (Q(1,8)+4*(Q(1,16)+Q(1,24)))/Q(7,8)**2
    price(Q(3,10**7)+L/10**6,w["all_angles"])
    check(0,-w["change"][1])
    check(w["price"],390000000000)
    check((Q(3,10**7)+Q(95,10**7))/(1-Q(3,10**7)),Q(1,100000))
    caps = [2523*10**6,2369*10**6]
    for row,cap in zip(r["filters"],caps,strict=True):
        require(len(row["row"])==4 and row["height"]==48993,"Retry rows")
        budget(row["bounds"],sum(abs(w) for m,w in row["row"]),cap,check)
    require(r["cost"]==2*sum(caps)+caps[1] and r["group"]==15,"Retry cost")
    check(r["cost"],T//80)
    for key,q in r["results"].items():
        for x,y in zip(q["price"],caps,strict=True):
            check(x,y)
        want = [0,0] if key=="twins" else [1,-1]
        require([u["top"] for u in q["arms"]]==want,"Retry outcome")
        if key!="twins":
            require(q["top_floor"]==2*(sum(caps)+caps[1]) and all(h[0] for h in q["paired"]),
                    "Retry identity")
            check(q["top_floor"],q["lead"])


def scores(p,b,g,m,check):
    require(p["seed"]==REG and p["ticks"]==10**14 and b["ticks"]==g["ticks"]==T and
            g["fresh_count"]==1932 and len(b["groups"])==len(g["references"])==149,"Seal")
    require(m["twice_unit"]==2*T,"Median units")
    for j,q in enumerate(g["old"]):
        a = b["old"][j]["arms"][1]
        goal = {"silent":384} if j else {"correct":305,"silent":79}
        require(all(q["reversed"][k]==goal for k in ("requested","collective","oracle")) and
                q["reversed"]["unsafe"]=={"wrong":305,"silent":79} and a["top"]==0 and
                (a["count"],a["rank"])==((0,-1) if j else (6,6)),"Archive")
        med = m["archive"][j]
        if j:
            require(q["unsafe_original"]==[15,63] and med["alice"]==med["bob"]==0 and
                    med["result"]["median"]==[0,0] and len(a["feasible"])==2,"Twins")
        else:
            require(a["message"]==24 and q["matches"][1][0] and
                    med["result"]["median"]==[1,-1],"Archive matched")
            check(2*q["price"],med["bob"])
            check(abs(med["bob"]-med["alice"]),2*q["price"])
            check(24,25)
            check(16,25)
            check(25,32)
    for n,group in g["results"].items():
        target = {"4":11,"wave":64,"mirror":0}.get(n,12)
        for key,setting in group.items():
            promised = 56 if (n,key)==("wave","low") else target
            for trial in setting.values():
                c = trial["counts"]
                require(c["promised"]==c["sufficient"]==promised and c["above_joint"]==target and
                        c["bad_pair"]==c["open_promise"]==0,"Promise or identity")
                for k,v in trial["methods"].items():
                    if k=="unsafe":
                        continue
                    require(v["wrong"]==v["partial"]==0 and (k=="top" or v["miss_promise"]==0) and
                            (k=="top" or v["both"]==target),"Classification")
    for setting,a,h in (("low",60,76),("high",66,80)):
        for s in ("clean","stress"):
            require(sum(r[setting][s]["methods"]["top"]["both"] for k,r in
                        g["results"].items() if k.isdigit())==a,"Top")
            require(m["counts"][setting+"_"+s]["fresh"]["median"]==h,"Median")
    for name,n,c,h in (("fresh",48,134,126),("picard",12,34,34)):
        vals = g["transfer"][name]
        for key,count in (("clean",c),("robust",h),("stale",c)):
            q = [r["scores"][key] for r in vals]
            require(sum(sum(v.values()) for v in q)==3*n and
                    sum(v.get("silent",0) for v in q)==3*n-count and
                    sum(v.get("wrong" if key=="stale" else "correct",0) for v in q)==count,
                    "Transfer")
        for row in vals:
            check(row["peak"]*10**6,row["bound"])


def run(args):
    name = "verify234.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    src = pins(*FILES,*(k+"234."+f for k in JOBS for f in ("json","py")))
    data = [json.loads((HERE/(k+"234.json")).read_bytes()) for k in JOBS]
    for obj in data:
        require(all(src[k]==v for k,v in obj["inputs"].items()),"Pin")
    d,p,b,g,e,r,m = data
    clauses = []
    def check(x,y,strict=True):
        require(0<=x and (x<y if strict else x<=y),("Comparison",x,y))
        clauses.append(le(Q(x),Q(y),strict))
    instruments(d,e,r,check)
    scores(p,b,g,m,check)
    law = proof("AnonymousFrame",LAWS)
    audit = arithmetic({"bound"+str(i):clauses[i:i+18] for i in range(0,len(clauses),18)})
    require(sum(audit["counts"].values())==len(clauses) and start==engine(),"FormalGen change")
    print(law["status"],len(LAWS),"laws",len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           scope="Ordered inequalities, Boolean path, conditional lower bound and integer costs. "
                 "Sorting, the antipodal theorem, analytic and interval calculations, "
                 "the experiment and extraction are external to the kernel.")


if __name__=="__main__":
    run(options(__doc__))

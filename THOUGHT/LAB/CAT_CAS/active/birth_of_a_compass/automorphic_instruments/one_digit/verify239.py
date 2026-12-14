"""Bind exact scalar witnesses, code costs and transfer counts to FormalGen kernel checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
import re
import subprocess

from bound235 import load
from certificate239 import lean_tables
from cover210 import proof as arithmetic
from digitbase import HERE,options,finish,pins,require
from order212 import engine
from prove210 import le
from theory194 import proof
from verify188 import find_lean_binary

JOBS = ("scan","graph","pairs","mix","certificate","limits","review",
        *(g+"_"+s for g in ("low","high") for s in ("wave","read","cosine","binding","cycle")))
SRC = ("verify239.py","test_239.py","PacketRanks.lean","order212.py","prove210.py",
       "digitbase.py","verify188.py","cover210.py","theory194.py")
LAWS = ("enumeration","cycle","compose","sixInputs","fourInputs","separate","noYOnly",
        "sufficient","extension","denseInputs","denseSeparate")


def verify(data,check):
    source = (HERE/"PacketRanks.lean").read_text()
    c = data["certificate"]
    require(lean_tables()==c["lean_tables"] and c["lean_tables"] in source,"Table mismatch")
    graph = source.split("def edges :")[1].split("def code")[0]
    edges = [list(map(int,row)) for row in re.findall(r"\((\d),(\d)\)",graph)]
    require(edges==c["union"] and c["repairs"]==[0,1,2,3,3,0],"Conflict edges")
    require(c["count"]==12160 and c["examples"]==[[0,7,13],[8,20,26]],"Replays")
    require(data["limits"]["cycle"]["links"]==[0,3] and
            data["limits"]["dense"]["combinations"]==216,"Limits")
    for n in (6,12,24,36):
        m = (n-1).bit_length()
        check(2**(m-1),n)
        check(n,2**m,False)
    for g,loops,initial in (("low",25,438),("high",9,476)):
        b = data[g+"_binding"]
        d = data["graph"]["results"]["nominal"]["local"][g]["rank"]
        require(b["stats"]["nominal"]["sizes"]["1"]==initial and len(d["loops"])==loops
                and d["chi"] is None,"Block graph")
        check(0,b["slack"]["axis"])
        check(0,b["slack"]["mixed"])
        for key,h in b["stats"].items():
            a = h["scores"]
            require(h["n"]==h["oriented"]==560 and
                    a["frozen"]["failures"]==a["pair"]["failures"] and
                    a["split"]["guaranteed"]==560,"Block")
            check(a["frozen"]["guaranteed"],a["split"]["guaranteed"])
            check(a["one"]["guaranteed"],a["split"]["guaranteed"],False)
        fail = data[g+"_cycle"]["fail"]["nominal"]
        check(9*560,10*(560-len(fail[0])))
        check(len(fail[1]),len(fail[0]))
    h = data["low_cosine"]["failed"]
    check(h["rank"],h["required"])
    for k,t in data["mix"]["results"].items():
        a = t["totals"]["scores"]
        f = data["pairs"]["results"][k]["forecast"]
        d = c["diagnostics"][k]
        require(f==t["observed"]==a["pair"]["failures"] and len(f)==182
                and not t["missed"] and not t["spurious"] and
                d["failures"]==d["overlap"]==[2603,2830] and
                d["counts"]=={"0":3658,"1":180,"2":2},"Mixed forecast")
        check(a["frozen"]["guaranteed"],a["frozen"]["realized"])
        check(a["frozen"]["realized"],a["pair"]["realized"])
        check(a["pair"]["realized"],a["split"]["realized"])
        check(a["split"]["realized"],3840)
        z = data["review"]["graphs"][k]["mixed"]
        require(z["edges"]==36*37//2 and len(z["loops"])==len(z["clique"])==36,"Full graph")
    for d in data["review"]["changes"]:
        a,b = d["clean"],d["reply"]
        require(not b["pruned"] and not a["decisive"] and b["decisive"],"Policy gap")
        check(Q(a["reply_min"]),Q(b["reply_min"]))


def run(args):
    name = "verify239.json"
    require(not args.write or not (HERE/name).exists(),"Sealed")
    start = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean pin")
    data = {k:load(k+"239.json") for k in JOBS}
    src = pins(*SRC,*(k+"239.json" for k in JOBS),
               *sorted({k for d in data.values() for k in d["inputs"]}))
    for d in data.values():
        require(all(src[k]==v for k,v in d["inputs"].items()),"Digest mismatch")
    clauses = []
    def check(x,y,strict=True):
        require(0<=x and (x<y if strict else x<=y),("Comparison",x,y))
        clauses.append(le(Q(x),Q(y),strict))
    verify(data,check)
    law = proof("PacketRanks",LAWS)
    audit = arithmetic({"bound"+str(i):clauses[i:i+15] for i in range(0,len(clauses),15)})
    require(sum(audit["counts"].values())==len(clauses) and start==engine(),"Compiler drift")
    print(law["status"],len(LAWS),"laws",len(clauses),"comparisons")
    finish(name,src,args.write,engine=start,version=version,law=law,arithmetic=audit,
           scope="Rank algebra, integer witnesses at two supplied histories and a synthetic grid, "
                 "conditional independent message lower bounds, coloring at supplied edges, "
                 "and arithmetic on supplied counts. Numerical spectra, search and reduction to "
                 "the graph are separate computations.")


if __name__=="__main__":
    run(options(__doc__))

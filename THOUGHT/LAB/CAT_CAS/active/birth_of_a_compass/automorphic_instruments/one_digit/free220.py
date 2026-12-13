"""Check strictly passing opposite weights and certify the conditional interval bound through FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh free220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import subprocess

from band220 import check, committed, finish, options, pins, require
from cover210 import proof as arithmetic
from normal220 import read
from order212 import engine
from prove210 import le
from range220 import ACC
from theory194 import proof
from verify188 import find_lean_binary

SRC = ("free220.py","FreeAxis.lean","normal220.py","range220.py","gauge220.py","box220.py",
       "gauge.json","range.json","normal.json","cover210.py","prove210.py","order212.py",
       "verify188.py","theory194.py")


def examine(g,r,e,clauses):
    key = g["band"],g["packet"]
    require(key==(r["band"],r["packet"]),"Different packet")
    v = r["weights"]["41"]
    a,b = Q(v["lo"]),Q(v["hi"])
    width = b-a
    require(-2<=a<b<=2 and width==Q(v["width"]),"Width")
    # A local distinction needs one upper and two lower bounds.
    seen = []
    for t in g["probes"][:3]:
        d = t["results"]["37+41"]
        seen.append(read(t["controls"],d,2))
    require(seen[0]<e<min(seen[1:]),"Not strictly separated")
    clauses.extend([le(seen[0],e,True),le(e,min(seen[1:]),True)])
    if width<=2*ACC:
        clauses.append(le(width,2*ACC))
        return dict(key=key,full=False,broad=False)
    center = g["probes"][0]
    x,y = map(Q,center["results"]["37+41"]["weights"])
    full = a==-2 and b==2
    alpha = Q(1) if full else (width+2*ACC)/(2*width)
    examples = []
    for s,t in zip(map(Q,v["other"]),(a,b),strict=True):
        u,h = x+alpha*(s-x),y+alpha*(t-y)
        residual = max(abs(Q(row[0])+Q(row[1])*u+Q(row[2])*h) for row in center["controls"])
        require(max(abs(u),abs(h))<=2 and residual<e,"Not a legal strict witness")
        clauses.extend([le(max(abs(u),abs(h)),Q(2)),le(residual,e,True)])
        examples.append(dict(x=str(u),y=str(h),error=str(residual)))
    distance = Q(examples[1]["y"])-Q(examples[0]["y"])
    require(distance>2*ACC and (distance==4)==full,"No precision obstruction")
    clauses.append(le(2*ACC,distance,True))
    return dict(key=key,full=full,broad=True,witnesses=examples)


def run(write):
    committed("range","gauge","normal")
    src = pins(*SRC)
    before = engine()
    require(check("normal.json")["engine"]==before,"Verifier changed")
    ver = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in ver,"Lean version")
    law = proof("FreeAxis",("segment","free","price"))
    g,r = (check(k+".json") for k in ("gauge","range"))
    jobs = list(zip(g["rows"],r["rows"],strict=True))
    rows,clauses = [],[]
    for v,q in jobs if write else reversed(jobs):
        rows.append(examine(v,q,Q(g["cutoff"]),clauses))
    if not write:
        rows.reverse()
    clauses.sort()
    proofs = []
    for j in range(0,len(clauses),800):
        proofs.append(arithmetic({"axis"+str(i):clauses[i:i+40] for i in range(j,min(j+800,len(clauses)),40)}))
    require(sum(sum(t["counts"].values()) for t in proofs)==len(clauses) and engine()==before,
            "Arithmetic comparison count or engine change")
    stats = dict(centers=len(rows),full=sum(t["full"] for t in rows),broad=sum(t["broad"] for t in rows),
                 clauses=len(clauses))
    print(stats)
    finish("free.json",src,write,rows=rows,summary=stats,arithmetic=proofs,law=law,engine=before,version=ver,
           scope="Python extracts residuals and extremal witnesses for the recorded dyadic model. "
                 "Lean proves the interpolation and price laws and checks the supplied comparisons. "
                 "Strict feasibility need not identify a physical Maass state.")


if __name__=="__main__":
    run(options(__doc__).write)

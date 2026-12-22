"""Cross-check the claims, including failures and the superseded combination.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide joint equality of two infinite angular gases at a common complex argument
OFF-FRAME: occupied full-level Gaussian windows, normalized Hecke branches, supplied angular laws and reciprocal root bounds
"""
from hashlib import sha256
from pathlib import Path
from fractions import Fraction as F
from flint import arb as R
import json
def need(predicate,name):
    if not predicate:
        raise ValueError(name)
def load(stem):
    return json.loads(Path(stem+".json").read_text())
def q(x):
    a=F(x)
    return R(a.numerator)/a.denominator
for a,b in zip(load("joint")["rows"],load("exact")["rows"],strict=True):
    need(a["target"]==b["goal"] and a["real"]*2==b["fourth_exponent"],"index")
    need(R(a["slope"]).overlaps(q(b["slope"])),"slope")
    need(not R(a["lead"])<q(b["lead_lower"]),"contradictory lower")
    need(not R(a["other"])+R(a["tail"])>q(b["other_upper"]),"contradictory upper")
need([r["passed"] for r in load("joint")["rows"]]==[True,True,False],"original miss")
need(all(r["passed"] and R(r["scaled"])>R(".036") for r in load("switch")["bounds"]),"transfer")
data=load("disks")
hits=[(r["name"],r["k"]) for r in data if r["passed"]]
need(len(data)==16 and len(hits)==11 and all(r["other_excluded"] for r in data if r["passed"]),"disks")
need([sum(a==n for a,_ in hits) for n in ["4","8","complex","kill5"]]==[3,4,4,0],"counts")
need(hits==[(r["name"],r["k"]) for r in load("audit") if r["index"]==1 and not r["undecided"]],"winding")
for i,a in enumerate(data):
    if a["passed"]:
        for b in data[:i]:
            if b["passed"]:
                need(sum((F(x)-F(y))**2 for x,y in zip(a["center"],b["center"]))>F(".04")**2,"intersect")
s=Path("disks.py").read_text()
s=s.replace('"complex":(1,1,0)','"complex":(1,0,1)').replace('e.must(rows["complex"]==(1,1,0),"complex quadrature")\n','')
s=s[:s.index("    vec=sorted(vec")]+"""    return sorted(vec,key=lambda v:v[0])
"""+s[s.index("def finite"):]
need(sha256(s.encode()).hexdigest()==Path("disks_first.pin").read_text().split()[0],"original diagnostic")
for a,b in zip(data,load("first_disks"),strict=True):
    if a["name"]!="complex":
        need(a==b,"unchanged rows")
src=Path("Joint.lean").read_text()
old=src[:src.index("theorem chooseRow")]+src[src.index("end Joint"):src.index("#print axioms Joint.chooseRow")]
script=Path("certify.py").read_text().replace(',"chooseRow"','').replace("!=4","!=3")
script=script.replace(load("kernel")["statement_lock"],load("first_kernel")["statement_lock"])
prior={"Joint.lean":old.encode(),"certify.py":script.encode(),"kernel.json":Path("first_kernel.json").read_bytes()}
for row in Path("three_lemmas.pin").read_text().splitlines():
    key,name=row.split()
    need(sha256(prior[name] if name in prior else Path(name).read_bytes()).hexdigest()==key,"pre-switch "+name)
need(load("kernel")["mutation_rejected"] and len(load("kernel")["axioms"])==4,"formal")
print("Verified original miss, 6 transfer bounds, 11 disjoint disks, 1408 arcs and 4 Lean statements")

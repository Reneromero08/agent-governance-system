"""Score the four sealed wave lists without borrowing coverage from an unregistered search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q
from math import sqrt
import subprocess

from band224 import prior, scope, require, options, ASSIGNMENTS, FOURTHS, SEALED
from counts192 import audit
from cover210 import proof as arithmetic
from order212 import engine
from score198 import align
from sealed222 import DECISIONS
from strict_match import signature_ok
from synthesis224 import ARMS
from verify188 import find_lean_binary
from verify214 import threshold
from verify218 import reciprocal
from verify_shift212 import T, relative

DATA = ("primary","results","direct","weights","waves","eleven","catalogue","survey","synthesis",
        "profile_matches","profile_fourths","masked_matches","masked_fourths")
SRC = ("grade224.py","assign224.py","synthesis224.py","primary222.py","counts192.py","score198.py",
       "../node_guard/check_guard.py","../hardening/strict_match.py","verify218.py","verify214.py",
       "verify_shift212.py","order212.py","prove210.py","cover210.py","verify188.py",*(k+".json" for k in DATA))
FIELDS = ("match","count","fourth_ok","nodes","dense","joint","packet_full","packet_strict","full","strict")


def grade(bank,targets,order,arm,compare,rev):
    offered = bank["synthesis"]["rows"][arm]
    decisions = bank["masked_matches"]["matches"][arm]
    fourth = bank["masked_fourths"]["rows"][arm]
    waves = bank["waves"]["forms"]
    health = bank["results"]["health"]
    faults = {k[0] for k in health["faults"]}
    require(health["catalogue"]==bool(len(order)>=10 and bank["survey"]["covered"] and
                                      not bank["survey"]["flags"]),"Catalogue flag")
    expected = bank["primary"]["rows"]
    if arm=="prior":
        require(decisions==bank["profile_matches"]["matches"]["fixed"] and
                fourth==bank["profile_fourths"]["rows"]["fixed"],"Frozen control changed")
    report = reciprocal(dict(waves=bank["waves"],predictions=dict(rows=dict(fixed=offered)),
                             matches=dict(matches=dict(fixed=decisions))),compare)
    pairs = {j:waves[h]["index"] for h,j in decisions["pairs"]}
    require(len(pairs)==len(set(pairs.values()))==len(decisions["pairs"]),"Non-bijective match")
    complete = [i for i,f in enumerate(offered) if not f["abstained"] and
                not f["screen"]["unresolved"] and "failed" not in fourth[i]]
    if rev:
        complete.reverse()
    counts = audit([offered[i] for i in complete],[fourth[i] for i in complete])
    rows = []
    jobs = list(enumerate(zip(order,offered,fourth,expected,strict=True)))
    for i,(form,s,v,base) in jobs if not rev else reversed(jobs):
        idx = form["index"]
        ref = targets[idx]
        good = idx not in faults
        require((base["index"],base["packet"],base["valid"],base["abstained"])==
                (idx,i,good and health["catalogue"],s["abstained"]),"Alignment or eligibility")
        require(len(ref["searches"])==len(ref["ratios"])==2 and all(len(m)==7 for m in ref["ratios"]),
                "Incomplete mesh inventory")
        matches = pairs.get(i)==idx
        seen,gas = [],[]
        if not s["abstained"]:
            if signature_ok(v["roots"],4):
                for t in ref["searches"]:
                    if len(t["zeros"])>=4:
                        seen.append(abs(Q(str(v["roots"][3]))-Q(t["zeros"][3])))
            gas = [[relative(x,y) for x,y in zip(s["ratios"],mesh,strict=True)] for mesh in ref["ratios"]]
        held = [compare("fourth",e,Q(1,1000)) for e in seen]
        ratios = [compare("ratio",z,T*T,True) for mesh in gas for z in mesh]
        fourth_ok = len(held)==2 and all(held)
        dense = len(ratios)==14 and all(ratios)
        nodes = matches and i in complete and fourth_ok
        joint = nodes and dense
        local = bool(joint and good and base.get("clean") and base["weight"]["through157"])
        precise = local and base["weight"]["quarter"]
        row = dict(packet=i,index=idx,abstained=s["abstained"],match=matches,count=i in complete,
                   fourth_ok=fourth_ok,nodes=nodes,dense=dense,joint=joint,packet_full=local,
                   packet_strict=precise,full=local and health["catalogue"],strict=precise and health["catalogue"],
                   reference_ok=good,fourth=list(map(str,seen)),ratio2=[list(map(str,m)) for m in gas])
        if arm=="prior":
            require(all(row[k]==base[k] for k in ("match","nodes","dense","full","strict")),
                    "Recomputed control differs from primary222")
        rows.append(row)
    rows.sort(key=lambda v:v["packet"])
    failed = {k:[t["packet"] for t in rows if not t[k]] for k in FIELDS}
    summary = {k:len(rows)-len(failed[k]) for k in FIELDS}
    z = [(Q(x),r["packet"],i) for r in rows for i,x in enumerate(r["fourth"])]
    g = [(Q(x),r["packet"],i,j) for r in rows for i,m in enumerate(r["ratio2"]) for j,x in enumerate(m)]
    peak = dict(fourth=[float(max(z)[0]),*max(z)[1:]] if z else None,
                ppm=[1e6*sqrt(float(max(g)[0])),*max(g)[1:]] if g else None)
    print(arm,summary,peak,flush=True)
    return dict(rows=rows,counts=summary,failed=failed,peak=peak,matching=report,certificates=counts)


def run(args):
    prior.committed(*SEALED,*ASSIGNMENTS,*FOURTHS,*DECISIONS,*DATA)
    src = prior.pins(*SRC)
    before = engine()
    ver = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in ver,"Lean version")
    bank = {k:prior.check(k+".json") for k in DATA}
    order = align(bank["catalogue"]["forms"],bank["eleven"]["packets"],11)
    targets = {r["index"]:r for r in bank["direct"]["forms"]}
    n = len(order)
    require(n==len(targets)==len(bank["waves"]["forms"]) and
            set(ARMS)==set(bank["synthesis"]["rows"])==set(bank["masked_matches"]["matches"])==
            set(bank["masked_fourths"]["rows"]),"Incomplete panel")
    seq,labels = [],Counter()
    def compare(name,x,y,strict=False):
        stmt,ok = threshold(x,y,strict)
        seq.append(stmt)
        labels[name]+=1
        return ok
    out = {k:grade(bank,targets,order,k,compare,not args.write)
           for k in (ARMS if args.write else reversed(ARMS))}
    def misses(a,k):
        return set(out[a]["failed"][k])
    k = "prime37"
    test = {}
    for a in ("prior","empty"):
        test["gain_"+a] = len(misses(a,"joint"))>len(misses(k,"joint"))
        test["preserve_"+a] = not (misses(k,"match")-misses(a,"match"))
    test["equal_full"] = misses("full","joint")==misses(k,"joint")
    test["all_waves"] = not misses(k,"joint")
    test["boundary"] = bool(bank["primary"]["summary"]["miss163"])
    places = bank["primary"]["locations"]
    raw = {a:sum(t["arms"][a]["located"] for t in places) for a in ("fixed","profile")}
    test["profile"] = raw["profile"]>raw["fixed"] if places else None
    print("Predictions",test,"location counts without catalogue gate",raw,flush=True)
    seq.sort()
    receipts = []
    for j in range(0,len(seq),960):
        receipts.append(arithmetic({"test"+str(i):seq[i:i+48] for i in range(j,min(j+960,len(seq)),48)}))
    require(sum(sum(r["counts"].values()) for r in receipts)==len(seq)==sum(labels.values())
            and before==engine(),"Proof inventory")
    prior.finish("wave_score.json",src,args.write,arms=out,tests=test,location=raw,n=n,
                 health=bank["results"]["health"],version=ver,engine=before,counts=dict(labels),arithmetic=receipts,
                 scope="All admissions. Full includes the catalogue gate. Packet_full drops only that gate. "
                       "Strict adds the corrected guide requirement. Joint uses only identity, count, fourth and ratios. "
                       "Peak arrays give value, packet, mesh and for gas also site. Lean checks the supplied "
                       "rational thresholds. Python computes counts, matches, errors and gates.")


if __name__=="__main__":
    with scope():
        run(options(__doc__))

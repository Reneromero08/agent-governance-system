"""Witness the exact cost of a common message over 99 usable states with the four-state obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh colors212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations
from math import sqrt

from band212 import check, finish, options, pins, require
from bridges212 import old, one
from cover210 import proof as arithmetic
from lengths212 import LEVELS, segments
from menu210 import SITES
from order212 import engine
from prove210 import le
from span212 import MODES, extra, restore
from theory194 import proof

SRC = ("colors212.py","ThreeReplies.lean","order212.py","bridges212.py","span212.py","lengths212.py",
       "bridges.json","span.json","enclosures.json","order.json","theory194.py","verify188.py","prove210.py",
       "cover210.py","gas_gap208.py","witness210.py","support210.py","enclose212.py")
LAWS = ("separate","three","noBit","policy")
FULL = (1<<len(LEVELS))-1
PANELS = (208,210,212)
PLAN = (24,25)
# x,y,z = 19,27,28. Their two common neighbours a,b = 25,21.
CORE = (((212,26),(25,19)), ((212,21),(25,27)), ((208,11),(21,27)),
        ((208,11),(21,28)), ((212,31),(19,27,28)))


def mask(group):
    return sum(1<<LEVELS.index(n) for n in group)


def names(bits):
    return [n for i,n in enumerate(LEVELS) if (bits>>i)&1]


def works(bad,classes):
    return all(any(x&m==0 for m in bad) for x in classes)


def binary(hard):
    if not hard:
        return set(range(1,(FULL+1)//2))
    return {v for v in range(1,(FULL+1)//2) if all(works(r,(v,FULL^v)) for r in hard)}


def split(cuts):
    return [mask(range(a,b+1)) for a,b in segments(LEVELS,cuts)]


def census(rows,mode):
    require(all(r[mode]["known"]==r[mode]["possible"] and not r[mode]["unresolved"] for r in rows),
            "Open cells need separate classifications")
    hard = {tuple(r["key"]):r[mode]["known"] for r in rows if min(r[mode]["known"])}
    winners = {b:binary([v for k,v in hard.items() if k[0]==b]) for b in PANELS}
    scan = []
    for size in range(1,4):
        for bs in combinations(PANELS,size):
            codes = set.intersection(*(winners[b] for b in bs))
            sample = min((min((c,FULL^c),key=lambda x:(x.bit_count(),x)) for c in codes),
                         key=lambda x:(x.bit_count(),x),default=None)
            rules = [v for k,v in hard.items() if k[0] in bs]
            if sample is not None:
                require(all(works(r,(sample,FULL^sample)) for r in rules),"Nonworking split")
            cuts = []
            for n in range(3):
                cuts = [list(q) for q in combinations(LEVELS[:-1],n) if all(works(r,split(q)) for r in rules)]
                if cuts:
                    break
            scan.append(dict(bands=list(bs),count=len(codes),example=None if sample is None else names(sample),
                             ordered=cuts))
    require(not scan[-1]["count"] and list(PLAN) in scan[-1]["ordered"],"Unexpected common capacity")
    # Check the five-obstruction argument without using the exhaustive census.
    for key,c in CORE:
        require(all(b&mask(c) for b in hard[key]),"Not a conflict")
    # Deleting any one of these four states from this small instance
    # permits a bit. This does not assert uniqueness on the full panel.
    keys = sorted({k for k,_ in CORE})
    minimal = []
    for skip in keys:
        values = [hard[k] for k in keys if k!=skip]
        x = next((k for k in range(1,(FULL+1)//2) if all(works(r,(k,FULL^k)) for r in values)),None)
        minimal.append(dict(removed=skip,example=None if x is None else names(x)))
    return dict(hard=[list(k) for k in hard],scan=scan,deletions=minimal)


def all_rows():
    for b,i,j,case in old():
        yield [b,i],j,{str(n):extra(case,n) for n in LEVELS}
    for r in restore()["rows"]:
        yield [212,r["index"]],r["packet"],r["series"]


def policy(series):
    # Every cell in this block must be excluded by the SAME site.
    answers = []
    for a,b in segments(LEVELS,PLAN):
        values = [[Q(series[str(n)]["cells"][j]["padded"]["lower"]) for n in range(a,b+1)]
                  for j in SITES]
        j = max(SITES,key=lambda k:min(values[k]))
        require(min(values[j])>=1,"No robust observation in this reply")
        answers.append(dict(site=j,first=a,last=b,bounds=list(map(str,values[j]))))
    return answers


def obstruction(series,labels):
    # Beating a site requires one length in this forbidden class with one
    # common weight vector on BOTH meshes. Keep the interior coordinates.
    out = []
    for j in SITES:
        v,n,t = min((Q(z["direct"][j]),n,tag) for n in labels for tag,z in series[str(n)]["attempts"].items())
        trial = series[str(n)]["attempts"][t]
        require(v<1 and len(trial["weights"])==n, "Missing common witness")
        out.append(dict(site=j,n=n,upper=str(v),trial=t,weights=trial["weights"]))
    return out


def run(write):
    src = pins(*SRC)
    version = engine()
    require(version==check("order.json")["engine"],"FormalGen changed since ordered proof")
    records = check("bridges.json")
    rows = records["rows"]
    require(len(rows)==len({tuple(r["key"]) for r in rows})==99 and records["excluded"]==[[210,17]],
            "Cohort")
    results = {mode:census(rows,mode) for mode in MODES}
    for mode,item in results.items():
        print(mode,"binary counts",[s["count"] for s in item["scan"]],"ordered",item["scan"][-1]["ordered"],
              "deletion controls",item["deletions"],flush=True)
    groups = {"failures":[]}
    attacks,answers = [],[]
    for j,(r,(key,packet,series)) in enumerate(zip(rows,all_rows(),strict=True)):
        require(one(key,packet,series)==r,"A compressed incidence row changed under replay")
        a = policy(series)
        answers.append(dict(key=key,packet=packet,replies=a))
        groups.setdefault("block"+str(j//6),[]).extend(le(Q(1),Q(n)) for ans in a for n in ans["bounds"])
        for idx,(state,labels) in enumerate(CORE):
            if tuple(key)==state:
                evidence = obstruction(series,labels)
                groups["failures"].extend(le(Q(t["upper"]),Q(1),True) for t in evidence)
                attacks.append(dict(id=idx,key=key,packet=packet,labels=labels,replies=evidence))
    attacks.sort(key=lambda v:v["id"])
    require([z["id"] for z in attacks]==list(range(5)) and len(groups["failures"])==35
            and sum(map(len,groups.values()))==99*18+35,"Certificate size")
    lo = min(Q(n) for ans in answers for z in ans["replies"] for n in z["bounds"])
    hi = max(Q(t["upper"]) for w in attacks for t in w["replies"])
    print("Ternary floor",sqrt(lo),"binary ceiling",sqrt(hi),flush=True)
    laws = proof("ThreeReplies",LAWS)
    checked = arithmetic(groups)
    print("Logic",laws["status"],"comparisons",sum(checked["counts"].values()),checked["status"])
    require(version==engine(),"FormalGen drift")
    finish("colors.json",src,write,cuts=PLAN,replies=answers,conflicts=attacks,results=results,
           ceiling=str(hi),floor=str(lo),scale=10**30,logic=laws,arithmetic=checked,
           scope="Retrospective. A fixed message is a function of length alone. The observation may use "
                 "both message and packet. Lean proves the logical reduction and individual rational comparisons. "
                 "Python binds these to the finite boxes. All earlier original grades and quarantines stand.")


if __name__ == "__main__":
    run(options(__doc__).write)

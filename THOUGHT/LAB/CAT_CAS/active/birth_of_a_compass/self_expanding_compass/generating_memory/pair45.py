"""Generate controllers, seal actions on unopened bags, grade in another process.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B pair45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a measurement rule by simulating opposing answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter, defaultdict
import subprocess
import sys

from link45 import (historical, halves, pick, checked, paired, require, PRIMARY, FUTURE,
                    fetch, seal, pin, HERE)
from trial45 import orders, LONG, fixed
from question45 import recover
from buyer45 import verify
from peer45 import get_peer, compare, PEER_PIN

START = 4556000
N = 48
ACTION = "f6c1bba800b2635d32bc4c36e40f0d529bb872be7bd5c4a24e4913c375669a51"
POLICY = "130c08001967044a9a8658cf215ed4a6dab88a2628f94df7704f61ca752552a8"


def files():
    names = ["buyer45.py","pair45.py","peer45.py","pair_protocol.md","trial45.py","fork45.py"]
    return {name:pin(HERE/name) for name in names}


def predict(mode):
    plan,ref = fetch("actions45")
    policy,stamp = fetch("policy45")
    require((ref,stamp)==(ACTION,POLICY),"plan drift")
    require(all(pin(HERE/f)==h for f,h in plan["files"].items()),"compiler drift")
    base,memory,parent = recover()
    require(parent==plan["reader"]==policy["reader"] and policy["mode"]=="separate","lineage")
    solve = get_peer()
    code,rule,*_ = historical()
    archive = []
    for i in range(N):
        seed = START+10*i
        material = halves(seed,LONG,code,rule)
        bag = {}
        for name,sides in orders(seed):
            _,book = pick(material,sides[:LONG])
            rows,_,trace = fixed(book,base,memory,"long")
            short,info,tail = fixed(book[-640:],base,memory,"short")
            mixed = compare(book[-640:],dict(terms=short,short=info,tail=tail),solve)
            rows.update(mixed["terms"])
            notes = {}
            for tag,length,size in (("near",1280,policy["seed"]),("wide",4096,416)):
                for style in ("old","spread","compiled","pairs","fixed"):
                    key = tag+"_"+style
                    rows[key],notes[key] = verify(book[-length:],base,memory,plan["fit"]["terms"],size,style)
            bag[name] = dict(terms=rows,queries=notes,trace=trace,tail=tail,
                             peer_inner=mixed["meta"]["inner_ops"])
        archive.append(bag)
        if (i+1)%8==0:
            print("sealed before grades",i+1,flush=True)
    seal("pair_predictions45",dict(records=archive,files=files(),peer=PEER_PIN,
         action=ref,policy=stamp),mode)


def score(mode):
    data,ref = fetch("pair_predictions45")
    require(data["files"]==files() and data["peer"]==PEER_PIN and data["action"]==ACTION and
            data["policy"]==POLICY and len(data["records"])==N,"stale record")
    code,rule,*_ = historical()
    totals = defaultdict(Counter)
    rows = []
    witnesses = []
    for i,bag in enumerate(data["records"]):
        seed = START+10*i
        future = halves(seed+2,FUTURE,code,rule)
        row = Counter()
        for name,sides in orders(seed):
            truth = sides[LONG:]
            jobs,book = pick(future,truth)
            memo = {}
            for key,(tbl,paid,work,installed) in bag[name]["terms"].items():
                require(paid<=(LONG if key.startswith("long") else 640),"cap")
                tag = str(tbl)
                if tag not in memo:
                    memo[tag] = checked(tbl,truth,jobs,book,code,rule)
                r = memo[tag]
                for scope in ([name,"primary"] if name in PRIMARY else [name]):
                    c = totals[scope+"/"+key]
                    c.update(r)
                    c.update(incorrect=r["complete"]-r["exact"],bill=work+r["cost"],
                             writes=installed,paid=paid,trials=1)
                    c["peak"] = max(c["peak"],paid)
                    info = bag[name]["queries"].get(key,{})
                    c.update({k:v for k,v in info.items() if k!="trace"})
                if name in PRIMARY:
                    row[key] += r["verified"]
                    if key in ("wide_compiled","near_compiled") and not r["verified"]:
                        witnesses.append([i,name,key,r,info])
        rows.append(dict(row))
    summary = {}
    for key in rows[0]:
        c = totals["primary/"+key]
        summary[key] = dict(**c,bags=sum(row[key]>0 for row in rows),
            noise=totals["fair/"+key]["writes"],late=totals["late/"+key]["incorrect"])
        print(key,*[summary[key][k] for k in
              ("verified","incorrect","paid","bill","noise","late","peak")],
              [c[k] for k in ("no_seed","blanks","one_sided","starved","both")])
    intervals = {}
    for window in ("near","wide"):
        a = window+"_compiled"
        intervals[a] = {k:paired(rows,a,k) for k in rows[0] if k!=a}
    lead,long = summary["wide_compiled"],summary["long44"]
    hit = (lead["verified"]>=long["verified"] and not lead["incorrect"] and
           lead["peak"]<=640 and lead["noise"]*10<=N and lead["bill"]<long["bill"])
    print("16x",hit,"increment",intervals["near_compiled"]["near_old"],
          "wide",intervals["wide_compiled"]["wide_pairs"])
    seal("pair_results45",dict(source=ref,target=hit,summary=summary,totals=totals,rows=rows,
         comparisons=intervals,misses=witnesses),mode)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        for step in (("learn_action45.py",),("pair45.py","predict"),("pair45.py","score")):
            subprocess.run([sys.executable,"-B",str(HERE/step[0]),*step[1:],"check"],check=True)
    elif len(sys.argv)==3 and sys.argv[2] in ("check","record"):
        {"predict":predict,"score":score}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("pair45.py check, or predict|score record|check")

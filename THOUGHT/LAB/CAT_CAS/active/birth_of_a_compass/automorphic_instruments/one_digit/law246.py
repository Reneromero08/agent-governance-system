"""Post-score replay. Does a learned ordering reduce the cost of a new challenge?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh law246.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover influential assumptions from anonymous intervention results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import Counter
from itertools import combinations
import json

from bound235 import pins,load
from forecast245 import PANELS
from grade246 import saved,OUT,smallest
from inspect240 import columns
from peel227 import digest,encoded,need,mode,lock,save
from policy246 import POLICY
from screen242 import source,near
from train245 import public,C,T,BUDGET,lesson_rows,features,oracle,CUT

RESULT = "law246.json"


def critical(values):
    a,b,c,d = sorted(values)
    return min(c-a,d-b,max(b-a,d-c))


def limits():
    return [2*sum(v for j,v in enumerate(BUDGET) if not s>>j&1) for s in range(8)]


def direct(x):
    q = critical(x)*C
    return tuple(q>r for r in limits())


def join(data):
    # Independent enumeration: join disjoint edges, or attach any fourth
    # report to one triangle. Neither the learned pricing tree nor the
    # earlier six-edge census is used.
    pairs = near(data)
    ids = range(len(data[2]))
    out = {tuple(sorted(p+q)) for p,q in combinations(pairs,2) if len(set(p+q))==4}
    for a,b in pairs:
        for c in range(b+1,len(ids)):
            if (a,c) in pairs and (b,c) in pairs:
                out.update(tuple(sorted((a,b,c,i))) for i in ids if i not in (a,b,c))
    return sorted(out)


def original(index,layout):
    cols = [i for j,i in enumerate(layout) if index>>j&1]
    need(all(i in (4,5,6) for i in cols),"Unrecognized control selected")
    return sum(1<<(i-4) for i in cols)


def ask(tree,layout,replies):
    q = []
    while "ask" in tree:
        s = original(tree["ask"],layout)
        q.append(s)
        tree = tree["yes" if replies[s] else "no"]
    if "recommend" in tree:
        return original(tree["recommend"],layout),q
    return tuple(sorted(original(k,layout) for k in tree["family"])),q


def check(data,models,layouts,grade):
    x = public(data)
    candidates = join(data)
    records = []
    cases = {}
    for t in candidates:
        vals = [x[i] for i in t]
        response = direct(vals)
        need(not response[0],"False join")
        costs = []
        profile = smallest([k for k in range(8) if response[k]])
        best = min(k.bit_count() for k in profile)
        for k,m in models.items():
            pick,path = ask(m["cheapest"]["tree"],layouts[k],response)
            family,trace = ask(m["complete"]["tree"],layouts[k],response)
            need(family==profile and pick in profile and pick.bit_count()==best,"Wrong recommendation")
            costs.append((len(path),len(trace),pick))
        need(len(set(costs))==1,"Decoder did not transfer")
        panel = "early" if t[-1]<CUT else "late" if t[0]>=CUT else "mixed"
        distinct = len({i//2 for i in t})==4
        records.append((t,panel,distinct,profile,best,costs[0]))
        if best==3:
            cases.setdefault(panel+("/four" if distinct else "/repeats"),
                             dict(rows=t,x=vals,critical=critical(vals)))
    result = {}
    for panel in PANELS:
        rows = [r for r in records if panel in (r[1],"all")
                or (panel=="historical" and r[1]!="early")]
        counts = Counter(r[3] for r in rows)
        need([[list(k),v] for k,v in sorted(counts.items())]==grade[panel]["patterns"],
             "Independent profile mismatch")
        distinct = [r for r in rows if r[2]]
        unsigned = {tuple(i//2 for i in r[0]) for r in distinct if r[4]==3}
        result[panel] = dict(warnings=len(rows),choose=sum(r[5][0] for r in rows),
                             complete=sum(r[5][1] for r in rows),
                             max_choose=max(r[5][0] for r in rows),max_complete=max(r[5][1] for r in rows),
                             four_levels=dict(Counter(r[4] for r in distinct)),
                             distinct_triples_of_controls=len(unsigned))
    return dict(panels=result,examples=cases,record_sha256=digest(encoded(records)))


def example(seed,tasks,index,centers):
    f = seed[index]
    t = [centers.index(c//C) for c in f[:4]]
    replies = []
    for s in range(8):
        sample = f[:4]+tuple(v if not s>>j&1 else 0 for j,v in enumerate(f[4:]))
        replies.append(oracle(sample,tasks).bit_count())
    x = [centers[i] for i in t]
    need(tuple(r==0 for r in replies)==direct(x),"Example changed")
    return dict(rows=t,levels=[i//2 for i in t],x=x,critical=critical(x),edges=replies)


def analyze():
    d = saved()
    policies = json.loads(lock(POLICY))
    results = json.loads(lock(OUT))
    need(pins(*policies["inputs"])==policies["inputs"] and pins(*results["inputs"])==results["inputs"],
         "Upstream evidence changed")
    models = policies["models"]
    layouts = {k:d["sessions"]["full"+k]["layout"] for k in models}
    order = sorted(range(8),key=lambda j:-limits()[j])
    need(len(set(limits()))==8,"Tied budgets")
    for k,m in models.items():
        need(m["nested"] and order==[original(s,layouts[k]) for s in m["order"]],"Order mismatch")
    gas,_ = source("mixed")
    cases = {}
    for tag in ("nominal","stress"):
        data = columns(gas,(7,),tag=="stress")
        cases[tag] = check(data,models,layouts,results["tags"][tag]["interventions"]["results"])
        print(tag,cases[tag]["panels"],cases[tag]["examples"],flush=True)
    centers = public(columns(gas,(7,),False))[:CUT]
    seed,_ = lesson_rows(centers)
    witness = example(seed,d["edges"],d["cases"]["silent"][0],centers)
    print("Cold control",witness,"order",order,"thresholds",[round(v/(T*C),9) for v in limits()])
    return dict(inputs=pins(OUT,POLICY,"law246.py"),order=order,limits=limits(),
                cases=cases,witness=witness)


if __name__=="__main__":
    write = mode()
    save(RESULT,encoded(analyze()),write)

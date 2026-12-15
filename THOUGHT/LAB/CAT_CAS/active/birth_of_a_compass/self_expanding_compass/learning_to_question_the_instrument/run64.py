"""Execute a frozen trial. Recreate every tree from the learned image without a saved solution.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
from collections import Counter,defaultdict
import sys
from random import Random
from source64 import hashes,require,fetch,seal,digest
from carrier64 import load,train
from cases64 import cases,inputs
from planner64 import build,gains
from replay64 import validate
from attest64 import check

READER = "af50966449cc90e7cd55a36684e12621299f3a05d5b69888e26fb9127088cc71"
ARMS = ("learn","world","old","independent","early","fixed","simple",
        "wide","greedy","unpriced","order")


def files():
    return dict(previous=inputs(),frozen=hashes("source64.py","school64.py","carrier64.py",
                "planner64.py","attest64.py","cases64.py","replay64.py","run64.py","protocol.md"))


def panel(j,case,code):
    family,W,deck,d,cost = case
    bundle = {}
    for label in ARMS:
        if family=="B6" and label not in ("learn","independent","early","old","world"):
            continue
        if family=="blind" and label not in ("learn","world","old","wide"):
            continue
        V,questions = W,deck
        if label=="order":
            V,questions = list(reversed(W)),list(deck)
            Random(6422030+j).shuffle(questions)
        arm = "learn" if label in ("order","world") else label
        strict = label!="world"
        trusted = label=="independent"
        tree,work = build(V,questions,d,code,arm,strict)
        verify = validate(tree,questions,V,d,strict,trusted,gains(code,arm),arm,
                          label in ("learn","world"))
        if family=="blind" or (family=="groups" and strict and not trusted):
            require(tree is None,"impossible calibration")
        if family.startswith("B") and arm=="old":
            require(tree is None,"constant gain")
        if label=="learn" and family=="pilot":
            require(verify.get("identified")==384,"pilot")
        bundle[label] = [digest(tree),work,verify]
    return dict(index=j,public=digest(case),name=family,count=len(W),deck=len(deck),
                limit=d,cost=cost,arms=bundle)


def run(mode):
    code,key = load()
    require(key==READER,"reader")
    attested = check(code)
    print("bounds",attested["rows"],flush=True)
    lock = files()
    rows = []
    totals = defaultdict(lambda:defaultdict(Counter))
    sizes = defaultdict(Counter)
    for j,case in enumerate(cases()):
        row = panel(j,case,code)
        rows.append(row)
        name = row["name"]
        sizes[name].update(row["cost"])
        sizes[name].update(cases=1,worlds=row["count"],menu=row["deck"])
        for arm,(_,work,observed) in row["arms"].items():
            aggregate = totals[name][arm]
            aggregate.update({"plan_"+k:v for k,v in work.items()})
            aggregate.update({k:v for k,v in observed.items() if k!="max"})
            aggregate["max"] = max(aggregate["max"],observed.get("max",0))
        if j<25 or j%30==29:
            print(j,name,row["count"]," ".join(k for k,v in row["arms"].items()
                                            if v[2]["solved"]),flush=True)
    require(lock==files(),"source changes")
    for g,p in totals.items():
        print(g,sizes[g]["cases"]," ".join(a+"="+str(s["solved"]) for a,s in p.items()),flush=True)
    seal("results64",dict(reader=key,attestation=attested,sources=lock,rows=rows,
                          totals=totals,sizes=sizes),mode)


if __name__=="__main__":
    m = sys.argv[1]
    require(m in ("record","check"),"mode")
    if m=="check":
        train("check")
    run(m)

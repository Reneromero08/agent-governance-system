"""Measure the availability of decisive phase products after committing the searches.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, retain a learned family and seek a decisive earlier or constructed trial
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/"value_of_a_trial"))
from bound_value import counts,decisions,require
from trial_worlds import ALL,TAPS,installation
from ceiling import analyze

PIN = "7a14bfca4a3d99b16923bc759079413a0691d7ab07529adf09f18eb7696a3568"


def diagnose():
    raw = (BASE/"family.holo").read_bytes()
    require(sha256(raw).hexdigest()==PIN)
    body = json.loads(raw)["geometry"]["coordinates"]["data"]
    parent = json.loads(body["parent"])["geometry"]["coordinates"]["data"]
    rules = [x for i,x in enumerate(parent["expressions"]) if body["prior"][1]>>i&1]
    measured = body["results"]["product"]
    counts_seen = Counter()
    alternatives = {}
    for k in range(384):
        row = parent["development"][k//24]
        w = installation(row["seed"]+k%24,row["n"])
        # Equality partitions suffice. Orient each sign by its first
        # row and choose a common reference mask for the analytic check.
        cols = [tuple(x==c[0] for x in c) for c in w.decks]
        for i,j in combinations(range(len(cols)),2):
            new = tuple(TAPS[0] if x==y else ALL^TAPS[0] for x,y in zip(cols[i],cols[j]))
            if len(set(new))<2:
                continue
            more = replace(w,decks=w.decks+(new,),prices=w.prices+(1,))
            size = len(more.decks)
            counts_seen.update(options=size,scored=1)
            _,pred = decisions(counts(more),{},rules)
            if len(set(pred.values()))==1:
                continue
            counts_seen.update(disagreement=size)
            oracle = analyze(more)
            ids = list(range(size))
            for t in range(size):
                wins = oracle(ids[t:]+ids[:t])[1]
                alternatives[k,i,j,t] = wins
                counts_seen["outcome_"+"".join(map(str,wins))] += 1
    for name in ("options","scored","disagreement"):
        require(counts_seen[name]==measured["bill"][name])
    for event in measured["selected"]["history"]:
        require(alternatives[tuple(event["action"])]==event["evidence"]["won"])
    critical = [(act,won) for act,won in alternatives.items() if sum(won)==1]
    print(dict(counts_seen),"decisive menus",len(critical),"sources",
          len({act[0] for act,won in critical}),"first",critical[:2])
    return dict(source=PIN,counts=counts_seen,decisive=critical)


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]))
    output = json.dumps(diagnose(),sort_keys=True,indent=2)+"\n"
    path = BASE/"missed.json"
    if sys.argv[1]=="record" and not path.exists():
        with path.open("x") as stream:
            stream.write(output)
    require(path.read_text()==output)

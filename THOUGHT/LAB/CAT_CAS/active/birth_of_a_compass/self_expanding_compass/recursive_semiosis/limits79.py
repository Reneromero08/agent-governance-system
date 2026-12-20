"""Retrospective error decomposition. No changes to acquisition or decisions.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run79.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer predictive relations and design a follow-up probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from run79 import scene,require

for bank,logs in json.loads(Path(__file__).with_name("plans79.json").read_text()).items():
    c = Counter()
    example = None
    for run in logs:
        w,order = scene(run["seed"])
        seen = order[:16]+[run["active"]]
        for j,masks in enumerate(run["masks"]):
            true = sum(1<<k for k in range(8)
                       if any(w[x][j]!=w[x^(1<<k)][j] for x in range(256)))
            witness = {x^y for x,y in combinations(seen,2)
                       if (x^y).bit_count()==1 and w[x][j]!=w[y][j]}
            require(all((m&sum(witness))==sum(witness) for m in masks+[true]),"necessity")
            # All coordinates except k form the largest model omitting k.
            for k in range(8):
                rest = 255^(1<<k)
                obs = {(x&rest,w[x][j]) for x in seen}
                conflict = len(obs)>len({u for u,v in obs})
                require(conflict==((1<<k) in witness),"mandatory iff isolated")
            c["true_variables"]+=true.bit_count()
            c["mandatory"]+=len(witness)
            c["unique_wrong"]+=len(masks)==1 and true!=masks[0]
            c["incomplete"]+=len(masks)==1 and masks[0]==true and len(
                {x&true for x in seen})<2**true.bit_count()
            c["complete_exact"]+=len(masks)==1 and masks[0]==true and len(
                {x&true for x in seen})==2**true.bit_count()
        for k,p in enumerate(run["plans"]["compass"]):
            if p is None:
                continue
            j,z = p
            x,y = order[192+2*k:194+2*k]
            failed = [w[x][j],w[y][j]]!=[z,1-z]
            m = run["masks"][j]
            c["unique_failure"]+=failed and len(m)==1
            if failed and len(m)==1 and example is None:
                bad = x if w[x][j]!=z else y
                prior = next(t for t in seen if t&m[0]==bad&m[0])
                example = (run["seed"],j,m[0],prior,bad,w[prior][j],w[bad][j])
    print(bank,dict(c),example)
